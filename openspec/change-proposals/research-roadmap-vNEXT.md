# Carnot Research Roadmap v815: Current-Milestone-Only Gate Policy (`current_milestone_only_v1`) Phase 1 Unblock, Victris v16 PITMonitor & Anytime-Valid E-Value Guard, and Frozen Qwen3.8-27B 900-Answer Human Energy Decisions

**Milestone:** 2026.12.815
**Created:** 2026-12-01 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.11.814, complete (`experiments_completed=2` in `results/operational_retro_2026_11_814.json`, `sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b`). Before `23:04 UTC` on 2026-11-30, a stale `.git/index.lock` blocked checkpoint commits and caused `Exp9619` to fail pre-tests three times (`Exp9620`-`Exp9621` and `Exp9623`-`Exp9631` cascade-skipped). At `23:04 UTC` (`commit 7eba13f760`), the operator cleared the stale lock, added full process-tree kill (`REQ-CONDUCTOR-KILLTREE-1`), and enacted the **VALIDATION GATE POLICY (`gate_policy = current_milestone_only_v1`, `REQ-CONDUCTOR-GATESCOPE-1`)**. Immediately afterward, both remaining ungated V814 tasks succeeded: `Exp9622` (`victris_v15_ready_score=1`, `85 passed in 24.37s`) and `Exp9632` (`reconciliation_ready_score=1`).
**Calendar-month rollover:** Today in UTC is `2026-12-01`. Per `_expected_next_milestone("2026.11.814")`, the milestone prefix rolls cleanly from `2026.11` to `2026.12.815`.
**Execution contract:** Exactly **14 tasks, Exp9633 through Exp9646**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V814 preserved queue](research-roadmap-v814-queue-preserved-20261201.yaml) (`sha256:68543abaf1060edff91336bd989d83bf097bfba9a11ea15ad366d5021e8db181`) and [V814 preserved design](research-roadmap-v814-preserved-20261201.md) (`sha256:c54baba9a279fdb4815bbd0b5f107df250aae6c52c92cf6a7a16608e849dfe55`) are saved byte for byte alongside `openspec/change-proposals/v814-capstone-inputs.json` (`sha256:3eb1ae976704173b6ca9096dcfa2eaf2f9fd1268cb168fa38720e64f5ab9d236`), `results/operational_retro_2026_11_814.json` (`sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b`), `results/experiment_9622_v814_victris_coupled_conformal_shield.json` (`sha256:cde98b72c237048704eaaddd666a346640ad863621a5edf1f8c8b21a150b4c62`), and `results/experiment_9632_v814_capstone.json` (`sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V814 proved and how the 2026-11-30 validation gate policy unblocks V815

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| Pre-unblock contract (`Exp9619`) | **SKIP x3 (`Pre-tests failing, self-heal failed`)** before `23:04 UTC` because a stale `.git/index.lock` blocked checkpoint commits. | Not a code defect in `v812_contract.py` or `Exp9564`; lock cleared at `23:04 UTC`. |
| Union & forward qualification (`Exp9620`-`Exp9621`) | **CASCADE-SKIPPED (`blocked_upstream_retired`)** behind `Exp9619`. | No union run occurred in V814. |
| Victris `v15_exp9622` (`Exp9622`) | **PASSED (`victris_v15_ready_score=1`, `verdict_class=null`)** after operator unblock: clean-env `direct_consumers` fixed, `85 passed in 24.37s`, `max_tick_ms=2.25ms`, `gate_policy=current_milestone_only_v1`. | Offline synthetic qualification only (`arena_sim` absent, `heldout_matches_played=0`). |
| Frozen Qwen3.8-27B & human-panel energy (`Exp9623`-`Exp9631`) | **CASCADE-SKIPPED (`blocked_upstream_retired`)** behind `Exp9619`. | No frozen `unsloth/Qwen3.8-27B-GGUF` logits or human-panel energy measurements yet. |
| V814 Capstone (`Exp9632`) & Retro | **PASSED (`reconciliation_ready_score=1`, `gate_policy=current_milestone_only_v1`)** after retained-input replay repair; recorded `experiments_completed=2` in `6.6 min`. | Historical FoVer G1-G4 (`paper_ready=true`) stays intact; `GAP-ORACLE-DISTINCT` and `GAP-DETECTOR-AUROC-4208` stay open. |

**Why V815 breaks the 25-milestone Phase 1 stall:** Every V815 task natively implements `gate_policy = current_milestone_only_v1`:
1. Every readiness gate (`contract_ready_score`, `union_remediation_ready_score`, `forward_validation_ready_score`, `victris_v16_ready_score`, and Phase 2-4 scores) depends strictly on checks of code created or changed in V815 plus every existing test importing a changed module.
2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) run AFTER gating checks inside a time-limited `health_run` recorded in required field `health_run`, and never change a gate, verdict, or score.
3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement only and never asserted in new tests. Only the external Victris 1000 ms reply budget stays a gate.
4. Every readiness artifact writes `gate_policy = current_milestone_only_v1`.

## Three biggest gaps between current state and PRD

1. **FR-12: an oracle-distinct factual verifier.** Moving older consumer shards to a non-blocking `health_run` lets `Exp9633`-`Exp9635` clear Phase 1 in minutes and execute the frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) 900-answer human-panel benchmark (`Exp9637`-`Exp9644`).
2. **FR-06/FR-11: autonomous continuous self-learning.** `Exp9636` builds on `Exp9622` (`v15_exp9622`) to ship Victris `v16_exp9636` with **PITMonitor (`2603.13156`)**, **Anytime-Valid E-Value Robustness Margins (`2610.23746`)**, **Confounded/Batch Conformal E-Prediction (`2603.11134`, `2503.13050`)**, **End-to-End Conformal Calibration (`2409.20534`)**, and 16-generation Conformal Elo (keeping only the external 1000 ms reply gate). `Exp9643` runs the frozen six-arm delayed learner (`Exp9132`) with E2E-020 recovery plus non-interfering `PITMonitor`/e-value shadows.
3. **FR-05/FR-08/NFR-01: reproducible, affordable whole-service execution.** Native `current_milestone_only_v1` gating removes the multi-hour historical-shard bottleneck, while `Exp9645` times complete cold/warm raw-text forward and durable adaptation costs with `PITMonitor`/`2610.23746` monitoring overhead and higher-order Ising (`2504.18486`, `2507.23621`), `dirmeier/ebm`, and `extropic-ai/codon_opt` external hardware leads.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V815. Generator weights stay frozen.

## Research recorded before experiment design

The V815 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-01 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *When Your Model Stops Working: Anytime-Valid Calibration Monitoring (`PITMonitor`)* ([`arXiv:2603.13156`](https://arxiv.org/abs/2603.13156), Mar 2026) | Mixture e-process over PIT with Bayesian changepoint detection in `Exp9636` (`v16_exp9636`), non-interfering shadow/slice in `Exp9643`-`Exp9644`, overhead in `Exp9645` | External 1000 ms reply gate only in `Exp9636`; shadow/diagnostic only in `Exp9643`-`Exp9645` |
| *Anytime-Valid Certification of Robustness Margins for Safe Control via E-Values* ([`arXiv:2610.23746`](https://arxiv.org/abs/2610.23746), Oct 2026) | Online closed-loop e-value robustness margin certification in `Exp9636`, non-interfering shadow/slice in `Exp9643`-`Exp9644`, overhead in `Exp9645` | Never alters frozen `Exp9126`/`Exp9132` primary bounds |
| *Conformal e-prediction in the presence of confounding* ([`arXiv:2603.11134`](https://arxiv.org/abs/2603.11134), Mar 2026) & *E-Values Expand the Scope of Conformal Prediction* ([`arXiv:2503.13050`](https://arxiv.org/abs/2503.13050)) | Confounded and batch anytime-valid conformal e-prediction in `Exp9636` and non-interfering diagnostic shadows/slices in `Exp9643`-`Exp9644` | Offline qualification (`verdict_class=null`) when `arena_sim` is absent; shadow only in `Exp9643`-`Exp9644` |
| *End-to-End Conformal Calibration for Optimization Under Uncertainty* ([`arXiv:2409.20534`](https://arxiv.org/abs/2409.20534), TMLR) | Decision-loss-aware calibration diagnostic in `Exp9636` and non-interfering slice in `Exp9643`-`Exp9644` | Diagnostic only; frozen primary bounds unchanged |
| *NeSySy: Synthetic Neurosymbolic Task Generation with Controlled Constraint Complexity* ([`arXiv:2611.19597`](https://arxiv.org/abs/2611.19597), Nov 2026) | Deferred post-panel neurosymbolic reference lead in `Exp9644` | Reference lead only; `Exp9637`-`Exp9644` run frozen teacher-forced forwards with `generated_tokens=0` |
| *Supporting Higher-Order Interactions in Practical Ising Machines* ([`arXiv:2504.18486`](https://arxiv.org/abs/2504.18486)), *Higher-Order Analog Ising Machines* ([`arXiv:2507.23621`](https://arxiv.org/abs/2507.23621)), `dirmeier/ebm`, `extropic-ai/codon_opt` | External hardware operation-mapping and JAX/Flax/Rust leads in `Exp9645` | External leads only; zero local FPGA, TSU, or quantum-annealer speedup claims |

Secondary channel notes: checked OpenReview (ICLR/TMLR/NeurIPS 2026 conformal optimization, energy-based attribute control, `ACCORD`), Semantic Scholar (`2507.02092` EBT, `2512.15605` ARM-EBM), HuggingFace Papers (Spilled Energy, conformal RAG factuality, CLIFT, MACI), GitHub (`dirmeier/ebm`, `extropic-ai/codon_opt`, `extropic-ai/torx`, `dek3rr/hamon`, `dcharlot-physicalai-bmi/ferrotherm`, `tchaumeny/RustIsing`, `srigas/jaxKAN`), Extropic (`Z1` 269,568 p-bits / <1 W, `Z1` Stick/Card, `Z1T`, `THRML`/`Torx`/`Thermalizers`; 2027 early access, no local hardware), and Logical Intelligence (`Kona 1.0`, `Aleph`; closed commercial stack, no public weights).

## Architecture

```mermaid
flowchart TD
  O["Authenticated Exp9097, Exp9126-Exp9632 authorities and preserved V814 records"]
  P["Validation Gate Policy (current_milestone_only_v1): gate on V815 code + direct importers; older shards in non-blocking health_run; timing reported only"]
  C["Exp9633: V815 14-task contract & V780-V814 replay authority under current_milestone_only_v1"]
  F["Exp9634: Three-lane clean-env scheduler & non-blocking health_run implementation"]
  V["Exp9635: V815 forward qualification under current_milestone_only_v1"]
  U["Exp9636: Victris v16 PITMonitor (2603.13156), E-Value Margins (2610.23746), Confounded/Batch Conformal E-Prediction, End-to-End Calibration, 16-Gen Conformal Elo"]
  Q["Exp9637: Frozen Qwen3.8-27B forward qualification"]
  A["Exp9638: Shard A (qids 0:100)"]
  B["Exp9639: Shard B (qids 100:200)"]
  D["Exp9640: Shard C (qids 200:300)"]
  J["Exp9641: Exact 900-answer cohort admission + Tail-CRC + GURI stats"]
  S["Exp9642: Five static calibrated binary-energy decision arms"]
  L["Exp9643: Six delayed-learning arms, E2E-020 recovery, PITMonitor/E-Value/Confounded-Conformal/OCS/CES/CAELUM/CARM/TRACE shadows"]
  E["Exp9644: Multi-lens audit + PITMonitor/E-Value/Confounded-Conformal/OCS/CES slices + NeSySy (2611.19597) leads"]
  K["Exp9645: Complete raw-text & durable adaptation service costs + PITMonitor/E-Value overhead + Higher-Order Ising/Flax/Rust leads"]
  Z["Exp9646: Unconditional 14-outcome capstone reconciliation preserving V789-V814 lineage with <10 MB sidecar offload"]
  P --> C --> F --> V --> Q
  O --> C
  O -. "qualified Exp9550, Exp9270 & Exp9564 scan_corpus" .-> F
  O -. "qualified Exp9258-Exp9566 + Exp9622 Victris v15" .-> U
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

Labels stay outside model inputs. Static fitting uses `TRAIN150`. Online fitting uses its separate `TRAIN100` initialization. `CAL50` guards promotion. `TEST100` retention never selects updates. All five GPU tasks run teacher-forced forwards only and generate zero tokens.

## Phase 1 — Current-Milestone Contract, Three-Lane Health-Run Scheduler, Forward Qualification, and Victris v16 PITMonitor & E-Value Guard (Exp9633-Exp9636)

`Exp9633` qualifies the 14-task V815 (`2026.12.815`) contract and isolates V814 alongside V780-V813 under `gate_policy = current_milestone_only_v1`: `contract_ready_score=1` depends strictly on checks of V815-created/changed code plus every existing test importing a changed module (100.0% owned coverage, ruff, mypy, spec coverage, `<10 MB` primary JSON, cold replay, zero wall-clock test assertions), while older historical/consumer shards run afterward inside a 600s non-blocking `health_run`.

`Exp9634` implements the three-lane clean-env scheduler (`python/carnot/reporting/v815_union_remediation.py`) closing the three `Exp9564` scheduling residuals and natively enforcing `current_milestone_only_v1` (gating strictly on V815 owned tests + direct importers; running older union shards afterward in a 900s non-blocking `health_run`).

`Exp9635` executes V815 forward qualification under `current_milestone_only_v1` (gating `forward_validation_ready_score` on V815 Phase 1 modules, direct importers, and E2E-018/021 checks; running older union shards afterward in a 900s non-blocking `health_run`), cleanly unlocking Phase 2 GPU work.

`Exp9636` has no upstream gate. Building directly on `Exp9622` (`v15_exp9622`, `victris_v15_ready_score=1`), it advances continuous self-learning (FR-11) and the Victris Arena Self-Improvement Floor to `v16_exp9636` in `python/carnot/victris/pitmonitor_evalue_guard.py` with **PITMonitor (`2603.13156`)**, **Anytime-Valid E-Value Robustness Margins (`2610.23746`)**, **Confounded/Batch Conformal E-Prediction (`2603.11134`, `2503.13050`)**, **End-to-End Decision-Loss Conformal Calibration (`2409.20534`)**, and **16-generation Conformal Elo**. Only the external Victris 1000 ms reply budget remains a timing gate; sub-5ms tick latency is a reported measurement only. Older Victris suites run in a clean-env 300s non-blocking `health_run`.

## Phase 2 — Collect Frozen Qwen3.8-27B Logits for the Unchanged Human Panel (Exp9637-Exp9641)

`Exp9637` qualifies serial versus `chunk128` teacher-forced forwards for frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) on GPU0 and projects all three 300-answer shard resource budgets (reporting projected wall-clock time without failing on duration). `Exp9638`-`Exp9640` share one collector module with per-qid checkpoints across disjoint lexical ranges (`0:100`, `100:200`, `200:300`) and hashed sidecars. `Exp9641` admits exactly the original 900 answers and 300 qids, cold-recomputes designated raw-vector statistics, retains upper-tail token-surprise and GURI summaries, and emits separate static (`TRAIN150`) and online (`TRAIN100`) views plus token-entropy sequences.

## Phase 3 — Static Energy Decisions, Continuous Self-Learning, and Multi-Lens Audit (Exp9642-Exp9644)

`Exp9642` fulfills the `Energy-Based Calibrated-Decision Training Floor` by fitting the five fixed binary Gibbs energy arms (`Exp9126`) on `TRAIN150`, calibrating temperature on `CAL50`, and sealing all `TEST100` typed decisions before evaluator access. `Exp9643` executes the continuous self-learning (FR-11) six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit recovery plus non-interfering shadows for **PITMonitor (`2603.13156`)**, **E-Value Robustness Margins (`2610.23746`)**, **Confounded/Batch Conformal E-Prediction (`2603.11134`, `2503.13050`)**, **End-to-End Conformal Calibration (`2409.20534`)**, and carried `OCS`/`CES`/`CAELUM`/`CARM`/`TRACE` shadows. `Exp9644` audits every eligible static and learning branch against frozen primary/secondary bounds plus descriptive slices and logs deferred post-panel reference leads (**NeSySy `2611.19597`**, `EGDR` `2611.04438`, `2611.29909`).

## Phase 4 — Complete Service Costs, Hardware Operation Limits, and Reconciliation (Exp9645-Exp9646)

`Exp9645` times every eligible raw-text forward and durable continuous-learning service end-to-end across three fresh processes, pairs **PITMonitor (`2603.13156`)** and **E-Value Robustness (`2610.23746`)** monitoring overhead with `OCS`/`CES`/`TRACE` escalation accounting, and maps measured component fractions to actual supported hardware operations (Amdahl ceilings, local KV260/PolarFire/GateMate limits, and external leads including **Higher-Order Practical & Analog Ising Machines (`2504.18486`, `2507.23621`)**, `dirmeier/ebm`, `extropic-ai/codon_opt`, Neuromorphic Constraint Compilation, `HyperIsing`, `KANELÉ`, `srigas/jaxKAN`, `ferrotherm`, Extropic `Z1`/`Z1T`/`THRML`, and Logical Intelligence `Kona 1.0`/`Aleph` with zero local speedup claims). `Exp9646` unconditionally reconciles all 14 V815 outcomes (`exp9633`-`exp9646`), recomputes stable historical G1-G4 via `scripts/publication_gate.py --json`, preserves V789-V814 lineage byte-for-byte, keeps primary JSON `< 10 MB` via hashed sidecars, records `gate_policy = current_milestone_only_v1` and `health_run`, and freezes exact continuation boundaries.

## Inherited methods and acceptance thresholds

V815 preserves all immutable scientific methods, arms, cohorts, and acceptance thresholds from `Exp9097`, `Exp9126`, `Exp9132`, `Exp9211`, `Exp9225`, `Exp9244`, `Exp9258`-`Exp9566`, `Exp9622`, and `Exp9632` without weakening any scientific bound:

- **Lossless corpus walk (`Exp9270` + `Exp9564`):** Preserve exact five-sentinel EOF traversal and zero skipped files.
- **Whole-answer forward statistics (`Exp9637`-`Exp9641`):** Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) via embedded `llama.cpp` tokenizer (no BOS, no chat template), literal `Question: ` / `Answer: ` prefix, right caps 256/768, `chunk128`, float64 `L_i`, `NLL_i`, `H_i`, `M_i=-L_i`, `D_i=-z_i[a_i]+L_(i+1)`.
- **Static binary Gibbs energy (`Exp9642`):** Five arms (`prevalence`, `probability_length`, `raw_energy`, `combined`, `combined_donor`), `TRAIN150` scaling, ridge `0.01`, L-BFGS-B zero start, `CAL50` temperature in `[0.5, 1, 2, 4]`, accept `<= 0.1`, reject `>= 0.9`, else escalate. `energy_increment_score=1` requires both combined Brier improvement lower bounds `> 0` (10000 paired `TEST100`-qid draws, seed `777121`, one-sided tail `0.05/2`) and no accepted-risk increase.
- **Continuous delayed self-learning (`Exp9643`):** `SHA256('v776-online'+qid)` split (`TRAIN100` init, ten 5-qid streams, `CAL50` guard, `TEST100` retention), fixed 57-column cubic B-spline basis, six primary arms, AdaGrad `lr=0.05`, L2 clip `1.0`, anchor `0.01`, `CAL50` promotion guard, atomic snapshots with genuine E2E-020 hard-exit recovery. `learning_signal_score=1` requires all five adaptive-spline future Brier lower bounds `> 0`, retained Brier upper `<= 0.005`, retained error upper `<= 0` (10000 paired stream draws, seed `778135`, tail `0.05/7`), and exact hard-exit recovery.
- **Descriptive and secondary audits (`Exp9644`):** Exact population Brier moments within `1e-12`, gauge shifts, secondary CES entropy reference, qualified `Exp9211`/`Exp9225`/`Exp9244` reducers, and all V805-V815 non-interfering diagnostic slices and deferred post-panel reference notes.

## Complete cost and hardware requirements

`Exp9645` uses the original first 20 `TEST` qids (60 siblings), three fresh processes, seed `776108`, probability parity `atol=1e-5 / rtol=1e-4`, and exact typed decisions. Separate cold load, warm uncached raw-text verification, cached-feature head costs, and durable online proposal/guard/fsync/recovery costs. Compute Amdahl ceilings `1/(1-f)` from measured nonoverlapping fractions only.

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1`, then time-limited non-blocking `health_run` across older shards under the unchanged 500 MB memory watchdog, clean-env Victris v16 (1000 ms reply gate; tick latency reported only), small-head fitting, bootstrap, and durable updates; keep primary JSONs `< 10 MB` via hashed sidecars. |
| Private disk | At least 2 GiB free for designated raw vectors, hashed sidecars, checkpoints, and logs; verify before model runs. |
| GPU0 RTX 3090 24 GB | Verify CUDA offload via `cached_current_model(gpu_index=0)` under the existing lease. Five model tasks run serially; leave GPU1 untouched. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0`. |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`); absent wheel qualifies `Exp9636` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches). |
| KV260 / PolarFire / GateMate | Preserve qualified Ising fabric (`k_max <= 5`), Linux CPU dispatch, and unchanged physical GateMate JTAG blocker; no hardware speedup claims. |
| Wishlist / external leads | Higher-Order Ising Machines (`2504.18486`, `2507.23621`), `dirmeier/ebm`, `extropic-ai/codon_opt`, Neuromorphic Constraint Compilation, `HyperIsing`, Constitutive KANs (`2611.26528`), `KANHard`, `KANELÉ` (`2512.12850`), `srigas/jaxKAN`, `ferrotherm`, Extropic `Z1`/`Z1T`/`THRML`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads until access and matching bottlenecks are measured. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1` and records required field `health_run`.

`Exp9633`-`Exp9635` use Claude Opus (`max_turns=100`) for current-milestone contract qualification, three-lane health-run remediation, and forward qualification. Formulaic runtime, sharded forward collection, and admission (`Exp9637`-`Exp9641`) use Codex `gpt-6.1-sol`. Scientific analysis, Victris v16 PITMonitor & E-Value Guard, continuous learning, complete cost, and reconciliation (`Exp9636`, `Exp9642`-`Exp9646`, with `Exp9646` at `max_turns=50`) use Claude Sonnet. All five GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (2-second floor, `generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9633`, `Exp9636`, and `Exp9646` have no structured upstream gate; `Exp9638`-`Exp9640` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9633-contract | None; authenticate own inputs |
| exp9634-union-remediation | exp9633-contract.contract_ready_score; exp9633-contract.replay_authority_ready_score |
| exp9635-forward-qualification | exp9634-union-remediation.union_remediation_ready_score |
| exp9636-victris-pitmonitor-evalue-guard | None; authenticate own inputs |
| exp9637-logit-runtime | exp9635-forward-qualification.forward_validation_ready_score; exp9633-contract.static_methods_ready_score |
| exp9638-logits-a | exp9633-contract.source_ready_score; exp9637-logit-runtime.logit_runtime_ready_score; exp9637-logit-runtime.shard_feasible_score |
| exp9639-logits-b | exp9633-contract.source_ready_score; exp9637-logit-runtime.logit_runtime_ready_score; exp9637-logit-runtime.shard_feasible_score |
| exp9640-logits-c | exp9633-contract.source_ready_score; exp9637-logit-runtime.logit_runtime_ready_score; exp9637-logit-runtime.shard_feasible_score |
| exp9641-logit-admission | exp9638-logits-a.logits_a_ready_score; exp9639-logits-b.logits_b_ready_score; exp9640-logits-c.logits_c_ready_score |
| exp9642-static-energy | exp9641-logit-admission.admission_ready_score; exp9633-contract.static_methods_ready_score |
| exp9643-delayed-learning | exp9641-logit-admission.admission_ready_score; exp9633-contract.online_methods_ready_score |
| exp9644-decision-audit | exp9641-logit-admission.admission_ready_score |
| exp9645-complete-cost | exp9637-logit-runtime.logit_runtime_ready_score |
| exp9646-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9633 through Exp9646, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9633-contract | results/experiment_9633_v815_contract.json |
| 2 | 1 | exp9634-union-remediation | results/experiment_9634_v815_union_remediation.json |
| 3 | 1 | exp9635-forward-qualification | results/experiment_9635_v815_forward_qualification.json |
| 4 | 1 | exp9636-victris-pitmonitor-evalue-guard | results/experiment_9636_v815_victris_pitmonitor_evalue_guard.json |
| 5 | 2 | exp9637-logit-runtime | results/experiment_9637_v815_logit_runtime.json |
| 6 | 2 | exp9638-logits-a | results/experiment_9638_v815_logits_a.json |
| 7 | 2 | exp9639-logits-b | results/experiment_9639_v815_logits_b.json |
| 8 | 2 | exp9640-logits-c | results/experiment_9640_v815_logits_c.json |
| 9 | 2 | exp9641-logit-admission | results/experiment_9641_v815_logit_admission.json |
| 10 | 3 | exp9642-static-energy | results/experiment_9642_v815_static_energy.json |
| 11 | 3 | exp9643-delayed-learning | results/experiment_9643_v815_delayed_learning.json |
| 12 | 3 | exp9644-decision-audit | results/experiment_9644_v815_decision_audit.json |
| 13 | 4 | exp9645-complete-cost | results/experiment_9645_v815_complete_cost.json |
| 14 | 4 | exp9646-capstone | results/experiment_9646_v815_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.815
milestone_title: Current-Milestone-Only Gate Policy (current_milestone_only_v1) Phase 1 Unblock, Victris v16 PITMonitor &
  Anytime-Valid E-Value Guard, and Frozen Qwen3.8-27B 900-Answer Human Energy Decisions
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9633-contract
  title: 'Exp9633: Qualify 14-task V815 contract and V780-V814 replay authorities under current_milestone_only_v1 gate policy
    with non-blocking repository health_run'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 30
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9633_v815_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
  - experiment_id: exp9619-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V814 (results/operational_retro_2026_11_814.json, sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b),
      Exp9619 skipped pre-tests three times before 23:04 UTC because a stale .git/index.lock blocked checkpoint commits. At
      23:04 UTC (commit 7eba13f760), the operator cleared the stale lock, added full process-tree kill, and enacted VALIDATION
      GATE POLICY (current_milestone_only_v1). Exp9633 runs on the unblocked checkout with gating checks scoped strictly to
      V815-created/changed code plus direct importers, zero wall-clock assertions, and older consumer shards moved to a time-limited
      non-blocking health_run.
    retire_if_same_verdict: true
  - experiment_id: exp9605-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9605-contract never launched across all 3 attempts because
      HEAD remained at 84522c99f7 and the five uncommitted V811-V812 test files (including untracked 75.8 KB test_v812_contract_9591.py)
      still exceeded the conductor's 1200s sequential (-n 0) smart-subset pre-test cap; zero v813 files were written. V814
      preserves V813 byte-for-byte (design sha256:a8e78f546cbc29ade74e4eda516ea7b758148a75a17ccf8bfc47f6ef6ee6859e, queue
      sha256:008d1b9ee8816440ad44d27eb1786a13ef725e2b0b7822e07b9a1a76802562ed), requires committing those five uncommitted
      V811-V812 test files before activation, reuses on-disk v812_contract.py directly as lean <200-line v814_contract thin
      wrappers (50 balanced consumer shards, max_workers=12, non-owning --no-cov), isolates V812-V813, and keeps test_v814_contract_9619.py
      strictly <180s sequential (-n 0) with 100.0 percent owned statement coverage.
    retire_if_same_verdict: true
  - experiment_id: exp9591-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: 'In V812 (results/operational_retro_2026_11_812.json, sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53,
      experiments_completed=0), Exp9591 Attempt 1 wrote all five V812 contract/evidence/test files (py_compile clean) before
      hitting the 4802s hard wall-clock cap without writing results/experiment_9591_v812_contract.json; Attempts 2-3 then
      hit the conductor''s 1200s sequential (-n 0) smart-subset pre-test timeout because the four uncommitted V811 test files
      (721.74s in Exp9590) plus the untracked 75.8 KB test_v812_contract_9591.py exceeded 1200s together. Exp9605 closes both
      bottlenecks: (1) flags the operator/conductor pre-activation checkpoint commit so uncommitted V811/V812 tests clear
      git status before V813 starts; (2) implements python/carnot/reporting/v813_contract.py and v813_contract_evidence.py
      as lean <200-line thin wrappers reusing v812_contract.py''s max_workers=12 LPT pool, non-owning --no-cov parallel_no_trace
      lane, and split v805-v807/v811 halves while adding split v812_contract_a/b (50 balanced consumer shards = 38 parallel
      reporting + 12 serial no-trace Victris); and (3) keeps tests/python/test_v813_contract_9605.py strictly <180s sequential
      (-n 0) via module-scoped memoized fixtures while keeping 100.0 percent owned statement coverage with zero exclusions.'
    retire_if_same_verdict: true
  - experiment_id: exp9577-contract
    verdict: complete_disqualified_v811_contract
    addressed_by: 'In V811, Exp9577 (results/experiment_9577_v811_contract.json, sha256:c959932bdaa7ad8db71f9339327ab3f0b92231645c61b7b762c172c4d10a5486,
      5,093,970 bytes) passed all 30/30 parallel reporting shards, all 3,203 gate checks (0 failed), and the <10 MB compact
      sidecar cap. It disqualified solely on two wall-clock bottlenecks: (1) unsplit owned_tests hit the 1800s per-shard cap
      (1800.04s, exit=-9) under coverage tracing and 8-worker contention; (2) total CPU-seconds across 41 shards reached 20,314s
      (+1800s owned_tests), exhausting the 4800s deadline during direct_consumers_v808_victris (deadline=26.4s) and killing
      v809_victris, v810_victris, ruff, mypy, and spec_coverage. Exp9591 closes both bottlenecks without weakening any assertion:
      it splits owned_tests into balanced owned_tests_a + owned_tests_b, splits unsplit >1000s historical shards (v805_contract
      12+12, v806_contract 14+14, v807_contract 15+15) plus v811_contract (17+17) for 48 consumer shards (36 LPT parallel
      reporting + 12 serial no-trace Victris), restricts coverage run tracing to the four owning shards (owned_tests_a, owned_tests_b,
      direct_consumers_core, direct_consumers_v783) while running the other 34 historical reporting shards in parallel_no_trace
      (--no-cov + unset COVERAGE_*), and raises ThreadPoolExecutor(max_workers=12) on the 24-thread / 125 GiB host.'
    retire_if_same_verdict: true
  - experiment_id: exp9535-contract
    verdict: complete_disqualified_v808_contract
    addressed_by: 'In V808, Exp9535 (results/experiment_9535_v808_contract.json, sha256:f08126f1b6b0f7b00036537fa33a5373d955b9c22d0f0bf07cdd91dc97584994,
      4,582,579 bytes) passed ALL 29 of 29 consumer shards (21 parallel_coverage reporting shards + 8 serial_no_trace Victris
      shards), all 2,555 gate checks, and the <10 MB compact sidecar cap. It disqualified solely because Attempt 1 missed
      3 lines [13, 17, 19] (99.67 percent) in scripts/experiments/experiment_9535_v808_contract.py before Attempt 2 fixed
      child() (11/11 statements covered in inv2) and timed out under chronological tail-straggler scheduling (owned_tests
      1585.9s, v807_contract 1042s, v806_contract 903s, v805_contract 901s). Exp9549 splits test_v808_contract_9535.py into
      two disjoint 15-node shards (33 shards total: 24 parallel reporting + 9 serial no-trace Victris), sorts parallel_commands
      LPT-first inside max_workers=8, and enforces a <15s pre-flight 100 percent CLI coverage gate before launching the 33-shard
      qualification run.'
    retire_if_same_verdict: true
  - experiment_id: exp9521-contract
    verdict: complete_disqualified_v807_contract
    addressed_by: In V807, Exp9521 (results/experiment_9521_v807_contract.json, sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431)
      passed 22 of 23 consumer shards (including all 4 serial_no_trace Victris shards v791_victris/v792_victris/v805_victris/v806_victris,
      100 percent owned statement coverage, and exact 14-task parity). It disqualified solely on direct_consumers_v790 (test_victris_ensemble_selfplay_9286.py:269,
      691.1s) because three legacy Victris test files (test_victris_energy_bot_9258.py in v788_contract_b, test_victris_epo_trainer_9272.py
      in v789, and test_victris_ensemble_selfplay_9286.py in v790) remained bundled inside parallel_coverage shards under
      8-worker contention and coverage run tracing. Exp9535 extracts all three legacy Victris test files into dedicated serial_no_trace
      shards alongside v791/v792/v805/v806/v807 (21 parallel_coverage reporting shards + 8 serial_no_trace Victris shards
      = 29 consumer shards), adds a permanent regression check forbidding any Victris test in parallel_coverage, offloads
      bulky tables to hashed sidecars so primary JSONs stay strictly under 10 MB, and qualifies contract_ready_score=1 and
      replay_authority_ready_score=1.
    retire_if_same_verdict: true
  - experiment_id: exp9507-contract
    verdict: complete_disqualified_v806_contract
    addressed_by: In V806, Exp9507 (sha256:13b38012072031fb08a82b59f27edda10d71773cd3a50767d4dba3edf0af3a86) completely fixed
      the _YAML_CACHE memory-leak and mutation regression, passing 18 of 20 consumer shards (all 8 formerly leaking historical
      shards plus v805_contract and v805_capstone), 100 percent owned statement coverage, and exact 14-task parity. It disqualified
      solely on direct_consumers_v791_victris (test_victris_conformal_belief_9300.py:313, 26.4s) and direct_consumers_v805_victris
      (test_victris_cfr_opponent_search_9496.py:409, 40.2s) because v806_contract.py dispatched Victris latency-sensitive
      shards inside ThreadPoolExecutor(max_workers=8) wrapped in coverage run tracing even though Victris imports zero owned
      reporting files, causing occasional ticks to exceed 5.0ms under 8-worker L3/SMT contention + trace overhead. Exp9521
      runs the 4 Victris consumer shards serially (concurrency=1) after the 8-worker reporting pool drains and without coverage
      tracing overhead, while preserving every Victris assertion and 100 percent owned reporting coverage across the 19 reporting
      shards + owned_tests.
    retire_if_same_verdict: true
  - experiment_id: exp9493-contract
    verdict: complete_disqualified_v805_contract
    addressed_by: 'In V805, the 11-milestone pre-test timeout wall cleared (116 passed in 244.24s) and Exp9493 (sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab)
      passed 9 of 17 consumer shards, 100 percent owned coverage, and exact 14-task parity, failing solely on 8 historical
      consumer shards (v788_contract_a, v788_contract_b, v788_capstone, v789, v790, v791_contract, v792_contract, v793_contract)
      due to two exact defects in python/carnot/reporting/historical_contract_inputs.py from commit 5a0cda32f1: (1) _cached_safe_load
      lowered _YAML_CACHE from 1_000_000 bytes to 100_000 bytes/str without an LRU size bound or defensive copy, triggering
      Memory leak: +541..+957MB teardown errors under pytest_memory_watchdog.py on all 8 shards, and (2) test_v788_contract_9255.py:651
      failed assert e.authority(root)[''ready''] in v788_contract_b from mutable cached YAML/root-state leakage. Exp9507 repairs
      both defects without weakening the 500 MB watchdog or any assertion, isolates V805 byte-for-byte, and qualifies all
      20 bounded consumer shards cleanly.'
    retire_if_same_verdict: true
  - experiment_id: exp9479-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V804, exp9479-contract never executed (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9479 could
      launch. V805 preserves V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e,
      design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V804 with read-only root memoization in Exp9493, closes the 4 Exp9326
      residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy Control ICML 2026 Spotlight
      reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame refinement, 2605.27482
      E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding payoff-guided verification
      allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann Attention Ising-coupling lead,
      2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9465-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V803, exp9465-contract never executed (experiments_completed=0, results/operational_retro_2026_11_803.json
      sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9465 could
      launch. V804 preserves V803 byte-for-byte (queue sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646,
      design sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V803 with read-only root memoization in Exp9479, closes the 4 Exp9326
      residuals in Exp9480, and integrates V804 arXiv/conference findings (2611.25981 Safe Subgame Resolving four-term safety
      certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise conformal risk control, CompCRC
      additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence + OpenReview 2026 KAN risk regimes,
      2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507 Specification-Guided Decoding,
      2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty, GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9451-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V802, exp9451-contract never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9437-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V801, exp9437-contract never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9423-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V800, exp9423-contract never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9409-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V799, exp9409-contract never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9395-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V798, exp9395-contract never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9381-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V797, exp9381-contract never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9367-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V796, exp9367-contract never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9353-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V795, exp9353-contract never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9339-contract
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V794, exp9339-contract never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9311-contract
    verdict: complete_blocked_v792_contract
    addressed_by: Exp9311 passed replay_authority_ready_score=1 across all 14 consumer shards, source_ready_score=1, static_methods_ready_score=1,
      online_methods_ready_score=1, and required_checks_passed=True. It blocked solely because V792 shipped 4 YAML tasks against
      a stale V790 design document. V793 programmatically writes both matching 14-task files together (exp9325-exp9338) with
      verified object/table/brace parity, isolates V792, raises v788_contract_b deadline to 1800s, and adds v792 shards (16
      total).
    retire_if_same_verdict: true
  - experiment_id: exp9297-contract
    verdict: complete_blocked_v791_contract
    addressed_by: Exp9297 failed for two exact reasons — V791 shipped only 9 YAML tasks against a stale V790 design doc, and
      direct_consumers_v788_contract timed out at 1200.06s (28 of 29 tests passed). V792 writes both matching 14-task files
      together and splits direct_consumers_v788_contract into two disjoint fast node-list shards (part a and part b) while
      isolating V791 into dedicated contract and victris shards (14 fast shards total).
    retire_if_same_verdict: true
  - experiment_id: exp9283-contract
    verdict: complete_disqualified_v790_contract
    addressed_by: Retain prior failure. Exp9283 timed out on direct_consumers_v788; Exp9311 splits v788_contract into two
      fast disjoint shards and isolates V780-V791 historical roots.
    retire_if_same_verdict: true
  - experiment_id: exp9241-contract
    verdict: complete_blocked_v787_contract
    addressed_by: Retain prior failure. Exp9311 keeps compact hashed sidecars (<10 MB primary), exact owned_changed_paths
      parity, and 14 balanced consumer shards.
    retire_if_same_verdict: true
  - experiment_id: exp9227-contract
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Commit 5930e6195a cleared smart pre-test skips and V792 embeds all 14 tasks verbatim.
    retire_if_same_verdict: true
  - experiment_id: exp9222-contract
    verdict: complete_blocked_v785_contract
    addressed_by: Retain prior failure. V792 mechanically verifies exact 14-task object and table parity across both contract
      files.
    retire_if_same_verdict: true
  - experiment_id: exp9208-contract
    verdict: complete_disqualified_v784_contract
    addressed_by: Retain prior failure. Exp9311 splits v788_contract into two disjoint shards and isolates V780-V791 historical
      roots.
    retire_if_same_verdict: true
  - experiment_id: exp9194-contract
    verdict: complete_disqualified_v783_contract
    addressed_by: Retain prior failure. Protocol-owner cold replay and isolated roots hold across V780-V791.
    retire_if_same_verdict: true
  - experiment_id: exp7329-contract
    verdict: complete_disqualified_v644_contract_mismatched_or_invalid
    addressed_by: Retain prior failure. V792 verifies all 14 ordered task objects across research-roadmap-vNEXT.md and research-roadmap.yaml.
    retire_if_same_verdict: true
  - experiment_id: exp7421-contract-ingestion
    verdict: complete_disqualified_stale_markdown_contract_with_method_ingestion
    addressed_by: Retain prior failure. V792 preserves V791 queue bytes and embeds research-roadmap-next.yaml verbatim inside
      research-roadmap-vNEXT.md.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V814 (2026.11.814), results/operational_retro_2026_11_814.json\
    \ (sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b) recorded two completed synthesis experiments:\
    \ Exp9622 (results/experiment_9622_v814_victris_coupled_conformal_shield.json, sha256:cde98b72c237048704eaaddd666a346640ad863621a5edf1f8c8b21a150b4c62,\
    \ victris_v15_ready_score=1, clean_env_direct_consumers_passed=True, gate_policy=current_milestone_only_v1) and Exp9632\
    \ (results/experiment_9632_v814_capstone.json, sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c,\
    \ reconciliation_ready_score=1, gate_policy=current_milestone_only_v1). Exp9619 skipped pre-tests three times before 23:04\
    \ UTC because a stale .git/index.lock had blocked checkpoint commits. At 23:04 UTC (commit 7eba13f760), the operator cleared\
    \ the stale lock, added full process-tree termination (REQ-CONDUCTOR-KILLTREE-1), and enacted the VALIDATION GATE POLICY\
    \ (gate_policy = current_milestone_only_v1, REQ-CONDUCTOR-GATESCOPE-1).\n\nV814 is preserved byte-for-byte in openspec/change-proposals/research-roadmap-v814-preserved-20261201.md\
    \ (sha256:c54baba9a279fdb4815bbd0b5f107df250aae6c52c92cf6a7a16608e849dfe55) and openspec/change-proposals/research-roadmap-v814-queue-preserved-20261201.yaml\
    \ (sha256:68543abaf1060edff91336bd989d83bf097bfba9a11ea15ad366d5021e8db181), alongside openspec/change-proposals/v814-capstone-inputs.json\
    \ (sha256:3eb1ae976704173b6ca9096dcfa2eaf2f9fd1268cb168fa38720e64f5ab9d236), results/operational_retro_2026_11_814.json\
    \ (sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b), results/experiment_9622_v814_victris_coupled_conformal_shield.json\
    \ (sha256:cde98b72c237048704eaaddd666a346640ad863621a5edf1f8c8b21a150b4c62), and results/experiment_9632_v814_capstone.json\
    \ (sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c).\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/v812_contract.py\
    \ (existing contract helper patterns, compact <10 MB sidecars, pre-flight CLI check)\n- python/carnot/reporting/v812_contract_evidence.py\
    \ (live-checkout collision checks, input pinning, compact tables)\n- python/carnot/reporting/v814_capstone_evidence.py\
    \ (completed V814 lineage and retained-input patterns)\n- python/carnot/reporting/historical_contract_inputs.py (V780-V814\
    \ isolated roots and bounded LRU _YAML_CACHE)\n- openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap.yaml\
    \ (activated V815 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9633: Qualify the 14-task\
    \ V815 (2026.12.815) execution contract and replay authorities under gate_policy = current_milestone_only_v1. Deliver\
    \ results/experiment_9633_v815_contract.json.\n1. Implement lean modules (each <=200 lines per tool call when writing)\
    \ at python/carnot/reporting/v815_contract_evidence.py, python/carnot/reporting/v815_contract.py, scripts/experiments/experiment_9633_v815_contract.py,\
    \ and tests/python/test_v815_contract_9633.py, plus openspec/change-proposals/v815-contract-inputs.json.\n2. Isolate V814\
    \ byte-for-byte alongside V780-V813 in historical_contract_inputs.py (recording Exp9622 victris_v15_ready_score=1, Exp9632\
    \ reconciliation_ready_score=1, and Exp9619 pre-unblock skips explicitly without altering any historical file or hash).\n\
    3. Authenticate exact 14-task V815 parity between openspec/change-proposals/research-roadmap-vNEXT.md and the activated\
    \ V815 YAML (Exp9633-Exp9646), plus immutable upstream authorities (Exp9097 human panel source, Exp9126 static energy\
    \ methods, Exp9132 online delayed-learning methods, Exp9211/Exp9225/Exp9244 reducers/shadows, Exp9550/Exp9564 union records,\
    \ Exp9622 Victris v15, Exp9632 V814 capstone).\n4. Enforce gate_policy = current_milestone_only_v1:\n   - GATING CHECKS\
    \ ONLY: run tests/python/test_v815_contract_9633.py plus EVERY existing test file that imports any module created or changed\
    \ by Exp9633 (including historical_contract_inputs.py if modified — e.g. test_historical_contract_input_cache.py), scoped\
    \ ruff check/format, strict mypy, scripts/check_spec_coverage.py, 100.0 percent owned statement coverage (zero missing,\
    \ zero excluded), cold replay, and <10 MB primary JSON via hashed sidecars. If nothing was checked or any gating check\
    \ did not run, fail the gate.\n   - ZERO WALL-CLOCK TEST ASSERTIONS: report test and shard durations as measurements only.\
    \ Never assert <180s or any other wall-clock limit in tests or in contract_ready_score.\n   - REPOSITORY HEALTH RUN: AFTER\
    \ all gating checks complete, run a time-limited (600s total cap) non-blocking health run across older historical/direct-consumer\
    \ shards (reusing v812_contract's clean-env non-owning --no-cov runner) and record what ran, every failure, and every\
    \ timeout in the required artifact field health_run. A health_run failure or timeout NEVER changes contract_ready_score,\
    \ replay_authority_ready_score, or honest_verdict.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every subprocess or test run that can take minutes, and inside any long loop with a 60-second heartbeat\
    \ so every silence gap stays below 600 seconds. Write every file over 200 lines in chunks of at most 200 lines with a\
    \ progress line between calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9633-* and SCENARIO-REPORT-9633-* requirements referencing gate_policy = current_milestone_only_v1.\n\
    3. Implement python/carnot/reporting/v815_contract_evidence.py, python/carnot/reporting/v815_contract.py, openspec/change-proposals/v815-contract-inputs.json,\
    \ scripts/experiments/experiment_9633_v815_contract.py, and tests/python/test_v815_contract_9633.py (with zero wall-clock\
    \ assertions). If historical_contract_inputs.py is updated to register V814, identify every existing test that imports\
    \ it and include those tests in the gating check list.\n4. Run all gating checks first: owned pytest with 100.0 percent\
    \ statement coverage across V815 owned/modified modules, every existing test importing a changed module, ruff check/format,\
    \ strict mypy, spec coverage, and cold replay. Verify non-empty check count and 100 percent pass rate.\n5. Run the time-limited\
    \ (600s cap) non-blocking repository health_run over older historical/consumer shards after gating checks finish; record\
    \ exact ran/passed/failed/timeouts lists and elapsed seconds in health_run with affects_gate=false.\n6. Offload bulky\
    \ tables to hashed sidecars so results/experiment_9633_v815_contract.json stays strictly below 10,485,760 bytes. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically via primary_publication, and reconcile openspec/,\
    \ _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9633), milestone\
    \ (2026.12.815), task_id (exp9633-contract), run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS\
    \ ([]), inference_substrate (cpu_deterministic_contract_v815), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: exact string current_milestone_only_v1.\n- health_run: object recording\
    \ what ran, passed, failed, timeouts, wall_time_s, and affects_gate=false for the post-gate older-milestone repository\
    \ health run.\n- honest_verdict: complete_positive_v815_contract or complete_disqualified_v815_contract.\n- verdict_class:\
    \ positive | disqualified | blocked | null | partial.\n- contract_ready_score: integer 0/1 (1 iff all current-milestone\
    \ gating checks ran and passed, 100.0 percent owned statement coverage with zero exclusions, exact 14-task V815 parity,\
    \ <10 MB primary JSON with authenticated compact sidecars, and cold replay passes; never depends on health_run or wall-clock\
    \ timing).\n- replay_authority_ready_score: integer 0/1 (1 iff V780-V814 isolated roots and historical lineage authenticate).\n\
    - source_ready_score: integer 0/1 (1 iff original human panel Exp9097 source authenticates).\n- static_methods_ready_score:\
    \ integer 0/1 (1 iff frozen Exp9126 static energy methods authenticate).\n- online_methods_ready_score: integer 0/1 (1\
    \ iff frozen Exp9132 online delayed-learning methods authenticate).\n- gating_checks, owned_statement_coverage, rows,\
    \ per_unit_rows, gate_check_summary, preconditions_checked, sample_size_budget, field_principles, current_work_receipts.\n\
    \nRun command: python3 scripts/experiments/experiment_9633_v815_contract.py\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9634-union-remediation
  title: 'Exp9634: Implement three-lane clean-env scheduler with current_milestone_only_v1 gating and time-limited repository
    health_run'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 30
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9634_v815_union_remediation.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9633-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9633-contract
    artifact_field: replay_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9620-union-remediation
    verdict: blocked_upstream_retired
    addressed_by: In V814, Exp9620 cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout. In V815,
      the stale git lock is cleared and both Exp9633 and Exp9634 operate natively under gate_policy = current_milestone_only_v1
      (gating strictly on current-milestone checks; older shards run in a non-blocking time-limited health_run; zero wall-clock
      test assertions).
    retire_if_same_verdict: true
  - experiment_id: exp9606-union-remediation
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9606-union-remediation cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9592-union-remediation
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9592-union-remediation cascade-skipped after exp9591-contract retired on Attempt 1 4802s cap and Attempts 2-3 1200s
      uncommitted smart-subset pre-test timeout. V813 unblocks exp9605-contract via thin-wrapper v812_contract reuse, pre-activation
      checkpoint hygiene, and <180s owned tests, allowing Exp9606 to close all three exact Exp9564 residuals via max_workers=12
      three-lane clean-env scheduling and balanced v805-v813 heavy halves.
    retire_if_same_verdict: true
  - experiment_id: exp9578-union-remediation
    verdict: blocked_gate_check_failed
    addressed_by: In V811, Exp9578 pre-gate blocked solely on exp9577-contract.contract_ready_score==0 after Exp9577 timed
      out on unsplit owned_tests and 8-worker coverage-traced reporting shards. V812 unblocks exp9591-contract via split owned_tests,
      split v805-v807/v811 shards, non-owning --no-cov, and max_workers=12, letting Exp9592 close all three exact Exp9564
      scheduling/budget residuals via the three-lane clean-env scheduler.
    retire_if_same_verdict: true
  - experiment_id: exp9564-union-remediation
    verdict: complete_disqualified_v810_union_remediation
    addressed_by: 'In V810, Exp9564 (results/experiment_9564_v810_union_remediation.json, sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4,
      93,508 bytes) closed shard_target_corpus (1800.67s -> 587.24s, PASSED, 0 failures), achieved 100.0 percent owned and
      modified statement coverage, and exited 0 on historical_module_2 and all four split heavy contract halves. It disqualified
      on exactly three scheduling/budget residuals: (1) running test_v788_capstone_9268.py::test_private_real_cli concurrently
      with the 764,150-file shard_target_corpus walk pushed one 60s scoped_provenance_9014.terminal() check past 60s (reason=terminal_checks;
      passed 100% in 256.13s in Exp9563 without corpus contention); (2) v810_union_remediation.py:343 wrongly required the
      entire multi-subprocess test_v781_capstone_9179.py::test_private_real_cli function to finish in <180s (passed 10/10
      in 267.18s with zero 180s subprocess timeouts); and (3) v810_union_remediation.py:160-169 swapped test_isolated_v780_to_v808_historical_roots
      (162.70s) into v809_contract_b alongside test_interleaved_generations (317.24s), pushing v809_contract_b (32/32 passed)
      to 957.27s vs a 900s budget cap. Exp9578 closes all three residuals directly without weakening any assertion.'
    retire_if_same_verdict: true
  - experiment_id: exp9551-forward-qualification
    verdict: complete_null_v809_forward_qualification
    addressed_by: 'In V809, Exp9550 (sha256:8d57bc4fc7b4ca4740a5cfdd7f5506423610ee5b79804083eea4965dfded2983) passed shard_remediation_ready_score=1
      closing all four Exp9326 residuals, and Exp9551 (sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43)
      ran 3303.35s completing 1420/1705 nodes before surfacing four exact mechanical union defects: non-owning --cov/COVERAGE_RCFILE
      leak into test_private_real_cli (v781_capstone 180s timeout, v788_capstone terminal_checks), HEAVY_CONTRACT_MAX_WORKERS=2
      pool starvation, unsplit heavy contract shards hitting 1800s, and shard_target_corpus hitting 1800s. Exp9564 directly
      closes all four Exp9551 defects before Exp9565 runs the full union.'
    retire_if_same_verdict: true
  - experiment_id: exp9536-validation-closure
    verdict: blocked_gate_check_failed
    addressed_by: In V808, exp9536-validation-closure (results/experiment_9536_validation_closure.json, sha256:70e72fa2af38bf6dc93cd81016d2b74d3f8b46139ab069dec9e4bc607c1690af)
      was refused at conductor pre-gate solely because exp9535-contract returned contract_ready_score=0 from 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 splits v808_contract, schedules
      parallel shards LPT-first, and enforces a <15s pre-flight 100% CLI coverage gate to qualify contract_ready_score=1 and
      replay_authority_ready_score=1 before Exp9550 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9522-validation-closure
    verdict: blocked_gate_check_failed
    addressed_by: In V807, exp9522-validation-closure (results/experiment_9522_validation_closure.json, sha256:99dd6baadb88ec7d035e34b3cb79ff485ec862c0294268be4db4b616dbf6207e)
      was refused at conductor pre-gate solely because exp9521-contract disqualified on direct_consumers_v790 (test_victris_ensemble_selfplay_9286.py:269
      still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris files (9258, 9272, 9286) into serial_no_trace
      (29 shards total) to qualify contract_ready_score=1 and replay_authority_ready_score=1 before Exp9536 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9508-validation-closure
    verdict: blocked_gate_check_failed
    addressed_by: In V806, exp9508-validation-closure was refused at conductor pre-gate solely because exp9507-contract disqualified
      on two Victris consumer shards run under 8-worker contention + coverage tracing. Exp9521 isolates the 4 Victris shards
      serially without coverage tracing to qualify contract_ready_score=1 and replay_authority_ready_score=1 before Exp9522
      launches.
    retire_if_same_verdict: true
  - experiment_id: exp9494-validation-closure
    verdict: complete_blocked_declared_gate
    addressed_by: In V805, Exp9494 (results/experiment_9494_validation_closure.json sha256:2a1b449870c2fae22ce0ed8cd03d43a0be1302b3a4cd522b696ae4a8e199a761)
      was refused at conductor pre-gate solely because exp9493-contract returned contract_ready_score=0 and replay_authority_ready_score=0
      from the _YAML_CACHE +541..+957MB teardown leak and mutable-cache bug on 8 historical shards. Exp9507 repairs both defects
      first so Exp9508 receives contract_ready_score=1 and replay_authority_ready_score=1 and closes all four Exp9326 residuals
      cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9480-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9480-validation-closure pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9466-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9466-validation-closure was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9452-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9452-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9438-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9438-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9424-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9424-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9410-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9410-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9396-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9396-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9382-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9382-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9368-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9368-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9354-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9354-validation-closure never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9340-validation-closure
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9340-validation-closure never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9326-validation-remediation
    verdict: complete_disqualified_v793_validation_remediation
    addressed_by: 'Exp9326 passed five_defect_controls=True, 100% owned coverage, and 12/13 original Exp9271 shards (862/862
      nodes). Exp9340 fixes the four exact measured residuals: (A) +519MB teardown memory leak in test_v788_corpus_prefilter_9256.py;
      (B) KeyboardInterrupt at ~940s on historical_successor_v790-v792 by raising deadline to 1800s with max_workers=2; (C)
      clean-checkout shard_consumers_v784 run; and (D) covering the 21 missing lines in modified_statement_coverage while
      removing the unrequested 85,913-test full_python_suite SIGKILL.'
    retire_if_same_verdict: true
  - experiment_id: exp9312-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Exp9312 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing
      replay_authority_ready_score=1 (14/14 shards). V793 programmatically emits exact matching 14-task files so Exp9325 passes
      both gates and Exp9326 executes all five Exp9271 shard remediations cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9298-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Exp9298 skipped in V791 solely because Exp9297 blocked on the V791 9-vs-14 planner mismatch and direct_consumers_v788_contract
      1200s timeout. V792 emits matching 14-task files and splits direct_consumers_v788_contract into two fast node-list shards
      so Exp9311 passes and Exp9312 executes all five Exp9271 shard remediations cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9284-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9284 skipped in V790 because Exp9283 timed out on direct_consumers_v788. Exp9311
      resolves the timeout cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 executed the full 1,226-node union and isolated five exact mechanical shard defects across its 13
      failing commands. Exp9312 fixes all five defects cleanly and verifies all 13 previously-failing shards pass individually
      before Exp9313 runs the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9256-corpus-prefilter
    verdict: complete_disqualified_v788_corpus_prefilter
    addressed_by: Retain prior failure. Exp9270 already achieved corpus_scan_ready_score=1 across all 775,834 files; Exp9312
      preserves Exp9270 lossless prefilter parity intact.
    retire_if_same_verdict: true
  - experiment_id: exp9181-validation-loop-repair
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9312 supplies authenticated historical baseline snapshots for Exp9125/Exp9139/Exp9181
      pins without relaxing any original SHA256 assertion.
    retire_if_same_verdict: true
  - experiment_id: exp9167-causal-validation
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9312 targets the exact five measured shard failures from Exp9271 rather than repeating
      an unmeasured validation repair.
    retire_if_same_verdict: true
  - experiment_id: exp9153-measured-validation
    verdict: complete_blocked_validation_prerequisite
    addressed_by: Retain prior failure. Exp9312 resolves the exact 9153 historical byte pin drift via immutable authenticated
      snapshots.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9312 fixes outside-checkout plugin import of scripts.conductor_gates and preserves
      all original receipt assertions.
    retire_if_same_verdict: true
  - experiment_id: exp9140-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9312 fixes the validation_schedule_9139 reference_drift that caused all 12 Exp9140
      setup errors in Exp9271.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V814, Exp9620 cascade-skipped behind Exp9619's pre-unblock\
    \ lock failure. In V810, Exp9564 (results/experiment_9564_v810_union_remediation.json, sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4)\
    \ landed lossless scan_corpus acceleration (587.24s) and surfaced three exact scheduling/budget residuals in the multi-lane\
    \ validation union runner. Now under operator commit 7eba13f760 (2026-11-30), the VALIDATION GATE POLICY separates current-milestone\
    \ gating checks from the older-milestone repository health run and removes wall-clock duration pass/fail assertions.\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/v815_contract.py (from Exp9633)\n- python/carnot/reporting/v810_union_remediation.py\
    \ (three-lane scheduler baseline and heavy partitions)\n- python/carnot/reporting/v788_corpus_prefilter.py (lossless scan_corpus\
    \ from Exp9564 — preserve 100% parity)\n- results/experiment_9564_v810_union_remediation.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9634: Implement the clean-env three-lane validation union and health-run scheduler in python/carnot/reporting/v815_union_remediation.py\
    \ under gate_policy = current_milestone_only_v1. Deliver results/experiment_9634_v815_union_remediation.json.\n1. Authenticate\
    \ Exp9633 contract_ready_score==1 and replay_authority_ready_score==1.\n2. Implement python/carnot/reporting/v815_union_remediation.py,\
    \ scripts/experiments/experiment_9634_v815_union_remediation.py, and tests/python/test_v815_union_remediation_9634.py\
    \ closing all three Exp9564 scheduling residuals (Lane 1 parallel_lpt -> Lane 2 low_contention_cli strictly after corpus\
    \ walk -> Lane 3 serial_victris, clean-env non-owning --no-cov scrubbing, balanced opposite-half partitions) AND separating\
    \ gating checks from the time-limited non-blocking repository health_run per current_milestone_only_v1.\n3. Enforce gate_policy\
    \ = current_milestone_only_v1:\n   - GATING CHECKS ONLY: run tests/python/test_v815_union_remediation_9634.py plus every\
    \ existing test importing any module created or changed by Exp9634, scoped ruff check/format, strict mypy, spec coverage,\
    \ 100.0 percent owned statement coverage (zero missing, zero excluded), and cold replay. Zero wall-clock assertions in\
    \ tests or gates!\n   - REPOSITORY HEALTH RUN: AFTER gating checks pass, run the three-lane scheduler across older historical/consumer\
    \ union shards under a 900s total cap, recording what ran, every failure, and every timeout in required artifact field\
    \ health_run (affects_gate=false). A health_run failure or timeout NEVER alters union_remediation_ready_score or honest_verdict.\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit\
    \ a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every subprocess or test\
    \ run, and inside long loops with 60-second heartbeats so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress line between calls.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9634-* and SCENARIO-REPORT-9634-* requirements.\n3. Implement python/carnot/reporting/v815_union_remediation.py,\
    \ scripts/experiments/experiment_9634_v815_union_remediation.py, and tests/python/test_v815_union_remediation_9634.py\
    \ (verifying all three scheduling fixes deterministically on controlled fixtures without wall-clock assertions).\n4. Run\
    \ all current-milestone gating checks (owned tests + direct importers + 100.0 percent owned coverage + ruff + mypy + spec\
    \ coverage + cold replay).\n5. Run the 900s time-limited non-blocking repository health_run through the three-lane scheduler\
    \ and capture full shard/failure/timeout telemetry in health_run (affects_gate=false).\n6. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, keep primary JSON <10 MB via hashed sidecars, publish via primary_publication,\
    \ and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT FIELDS:\n\
    - experiment_id (9634), milestone (2026.12.815), task_id (exp9634-union-remediation), run_date, duration_s, random_seed,\
    \ reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_validation_remediation), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: exact string current_milestone_only_v1.\n\
    - health_run: object recording what ran, passed, failed, timeouts, wall_time_s, and affects_gate=false.\n- honest_verdict:\
    \ complete_positive_v815_union_remediation or complete_disqualified_v815_union_remediation or complete_blocked_declared_gate.\n\
    - verdict_class: positive | null | blocked | disqualified | partial.\n- union_remediation_ready_score: integer 0/1 (1\
    \ iff all current-milestone gating checks ran and passed, all three scheduling residuals have verified deterministic unit/fixture\
    \ coverage, 100.0 percent owned coverage, and cold replay passes; never depends on health_run or wall-clock timing).\n\
    - residual_remediation_rows (3 rows for residual_1_post_corpus_cli_lane, residual_2_historical_module_2_budget, residual_3_balanced_heavy_contract_halves),\
    \ gating_checks, owned_statement_coverage, rows, per_unit_rows, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ field_principles, current_work_receipts.\n\nRun command: python3 scripts/experiments/experiment_9634_v815_union_remediation.py\n\
    Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9635-forward-qualification
  title: 'Exp9635: Execute V815 forward-qualification under current_milestone_only_v1 gate policy with non-blocking repository
    health_run'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 30
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9635_v815_forward_qualification.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9634-union-remediation
    artifact_field: union_remediation_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9621-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: 'In V814, Exp9621 cascade-skipped behind Exp9620/Exp9619. In V815, Exp9635 runs natively under gate_policy
      = current_milestone_only_v1: forward_validation_ready_score gates strictly on V815 current-milestone checks and direct
      importers, while older historical shards run afterward in a time-limited non-blocking health_run.'
    retire_if_same_verdict: true
  - experiment_id: exp9607-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9607-forward-qualification cascade-skipped after ungated
      exp9605-contract retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812
      test files. V814 unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers,
      and <180s owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9593-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9593-forward-qualification cascade-skipped behind exp9592-union-remediation. V813 unblocks exp9605-contract and exp9606-union-remediation
      first so Exp9607 runs the complete remediated V813 validation union once across max_workers=12 three-lane clean-env
      disjoint shards with <180s owned tests.
    retire_if_same_verdict: true
  - experiment_id: exp9579-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9579 cascade-skipped behind Exp9578 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks exp9591-contract and exp9592-union-remediation via split shards, non-owning
      --no-cov, and max_workers=12, allowing Exp9593 to execute the complete remediated V812 validation union once.
    retire_if_same_verdict: true
  - experiment_id: exp9565-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: In V810, exp9565-forward-qualification (results/experiment_9565_forward_qualification.json, sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a)
      refused at conductor pre-gate solely because exp9564-union-remediation returned union_remediation_ready_score=0 on three
      scheduling/budget residuals despite cutting shard_target_corpus to 587.24s and passing all heavy contract tests. Exp9578
      closes all three residuals (three-lane post-corpus CLI scheduler, honest historical_module_2 budget, and balanced heavy-contract
      halves) so Exp9579 runs the complete union once cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9551-forward-qualification
    verdict: complete_null_v809_forward_qualification
    addressed_by: 'In V809, Exp9551 (sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43) ran 3303.35s
      completing 1420/1705 nodes and failed on four mechanical defects: non-owning --cov/COVERAGE_RCFILE leak (v781_capstone
      180s timeout, v788_capstone terminal_checks), HEAVY_CONTRACT_MAX_WORKERS=2 starvation, monolithic contract shards hitting
      1800s, and shard_target_corpus hitting 1800s. Exp9564 closes all four defects and Exp9565 runs the unified 8-worker
      LPT clean-env union to reach forward_validation_ready_score=1.'
    retire_if_same_verdict: true
  - experiment_id: exp9537-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9537-forward-qualification cascade-skipped solely because exp9536-validation-closure blocked
      on exp9535-contract's 3-line Attempt-1 CLI coverage miss and Attempt-2 timeout despite 29/29 shards passing. Exp9549
      fixes CLI pre-flight coverage and LPT scheduling to unblock Exp9550 and Exp9551.
    retire_if_same_verdict: true
  - experiment_id: exp9523-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9523-forward-qualification cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files into serial_no_trace so Exp9536 closes the four Exp9326 residuals and Exp9537 completes the full validation union.
    retire_if_same_verdict: true
  - experiment_id: exp9509-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9509-forward-qualification cascade-skipped after exp9508-validation-closure was pre-gate blocked
      on exp9507-contract. Exp9521 fixes the 2-shard Victris contention defect so Exp9522 closes the 4 Exp9326 residuals and
      Exp9523 executes the complete validation union once.
    retire_if_same_verdict: true
  - experiment_id: exp9495-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V805, Exp9495 skipped on retired upstream Exp9494 after Exp9493 disqualified on the _YAML_CACHE memory-leak/mutation
      regression. Exp9507 fixes both defects and Exp9508 closes the four Exp9326 residuals before Exp9509 runs the complete
      remediated V806 validation union once.
    retire_if_same_verdict: true
  - experiment_id: exp9481-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9481-forward-qualification pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9467-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9467-forward-qualification was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9453-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9453-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9439-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9439-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9425-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9425-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9411-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9411-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9397-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9397-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9383-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9383-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9369-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9369-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9355-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9355-forward-qualification never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9341-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9341-forward-qualification never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9327-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Exp9327 skipped in V793 because Exp9326 finished 12/13 Exp9271 shards and disqualified on four exact mechanical
      residuals (+519MB teardown leak, tight 1050s successor deadlines, dirty count_validator_8567.py during v784 run, and
      21 uncovered modified lines + unrequested full_python_suite). Exp9340 closes all four before Exp9341 executes the complete
      union with deadline=1800 and bounded max_workers=2 on heavy shards.
    retire_if_same_verdict: true
  - experiment_id: exp9313-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Exp9313 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing
      replay_authority_ready_score=1. V793 fixes contract parity in Exp9325 and remediates all five Exp9271 shard defects
      in Exp9326 so Exp9327 executes the complete union once.
    retire_if_same_verdict: true
  - experiment_id: exp9299-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Exp9299 skipped in V791 because Exp9297 blocked on V791 9-vs-14 planner mismatch and direct_consumers_v788_contract
      timeout. Exp9311 fixes both and Exp9312 remediates all five Exp9271 shard defects so Exp9313 executes the complete union
      once.
    retire_if_same_verdict: true
  - experiment_id: exp9285-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9285 skipped in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 ran all 1,226 nodes in 3098.3s and isolated five exact mechanical shard defects. Exp9312 fixes and
      verifies all five defects and all 13 previously-failing shards before Exp9313 executes the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9257-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9270 cleared corpus_scan_ready_score=1 and Exp9312 clears all five Exp9271 shard
      defects.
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
    addressed_by: Retain prior failure. Exp9311 isolates V780-V791 roots and Exp9312 remediates all 13 failing shards before
      Exp9313 executes.
    retire_if_same_verdict: true
  - experiment_id: exp9196-forward-qualification
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9311 and Exp9312 supply verified replay and shard-remediation prerequisites.
    retire_if_same_verdict: true
  - experiment_id: exp9182-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9313 gates on Exp9312 shard_remediation_ready_score==1 rather than retired Exp9181/9182.
    retire_if_same_verdict: true
  - experiment_id: exp9168-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9313 runs only after Exp9312 qualifies all remediated shards.
    retire_if_same_verdict: true
  - experiment_id: exp9154-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9313 uses measured-cost parallel single-pass orchestration.
    retire_if_same_verdict: true
  - experiment_id: exp9140-v779-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9313 executes each obligation once with measured elapsed clocks and lossless corpus
      traversal.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9313 preserves every original assertion and real CLI receipt check.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V814, Exp9621 cascade-skipped behind Exp9620/Exp9619. In V815,\
    \ Exp9633 and Exp9634 operate cleanly under operator commit 7eba13f760's VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1).\
    \ Exp9635 performs V815 forward-qualification to gate Phase 2 frozen unsloth/Qwen3.8-27B-GGUF logit collection cleanly\
    \ without blocking Phase 2 on unrelated historical test shards or wall-clock duration assertions.\n\nVALIDATION GATE POLICY\
    \ (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone,\
    \ or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend\
    \ only on checks of the code that this milestone creates or changes. Those checks include every existing test that imports\
    \ a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct\
    \ consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks,\
    \ with a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health\
    \ run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n\n- python/carnot/reporting/v815_union_remediation.py (from Exp9634)\n- python/carnot/reporting/v815_contract.py\
    \ (from Exp9633)\n- python/carnot/reporting/v809_forward_qualification.py (node accounting, compact sidecar patterns,\
    \ E2E-018/021 checks)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9635: Execute V815 forward-qualification\
    \ under gate_policy = current_milestone_only_v1 to qualify Phase 2 frozen Qwen3.8-27B forward execution. Deliver results/experiment_9635_v815_forward_qualification.json.\n\
    1. Authenticate Exp9634 union_remediation_ready_score==1 and Exp9633 contract_ready_score==1.\n2. Implement python/carnot/reporting/v815_forward_qualification.py,\
    \ scripts/experiments/experiment_9635_v815_forward_qualification.py, and tests/python/test_v815_forward_qualification_9635.py.\n\
    3. Enforce gate_policy = current_milestone_only_v1:\n   - GATING CHECKS ONLY: run tests/python/test_v815_forward_qualification_9635.py,\
    \ every existing test importing any module created or changed by V815 Phase 1, E2E-018/021 private-path verification of\
    \ V815 reporting seams, scoped ruff check/format, strict mypy, spec coverage, 100.0 percent owned statement coverage (zero\
    \ missing, zero excluded), and cold replay. Zero wall-clock assertions!\n   - REPOSITORY HEALTH RUN: AFTER all gating\
    \ checks finish, run a time-limited (900s total cap) non-blocking repository health_run across older historical/consumer\
    \ shards via Exp9634's three-lane scheduler and record what ran, every failure, and every timeout in required artifact\
    \ field health_run (affects_gate=false). A health_run failure or timeout NEVER changes forward_validation_ready_score\
    \ or honest_verdict.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE\
    \ STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every\
    \ subprocess or test run, and inside long loops with 60-second heartbeats so every silence gap stays below 600 seconds.\
    \ Write any file over 200 lines in chunks of at most 200 lines with a progress line between calls.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9635-* and SCENARIO-REPORT-9635-* requirements.\n3. Implement python/carnot/reporting/v815_forward_qualification.py,\
    \ scripts/experiments/experiment_9635_v815_forward_qualification.py, and tests/python/test_v815_forward_qualification_9635.py\
    \ (zero wall-clock assertions).\n4. Run all current-milestone gating checks (owned tests + direct importers + E2E-018/021\
    \ V815 checks + 100.0 percent owned coverage + ruff + mypy + spec coverage + cold replay).\n5. Run the 900s time-limited\
    \ non-blocking repository health_run across older shards and store exact telemetry in health_run (affects_gate=false),\
    \ offloading bulky per-node tables to hashed sidecars so primary JSON stays <10 MB.\n6. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish via primary_publication, and reconcile openspec/, _bmad/traceability.md,\
    \ ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9635), milestone (2026.12.815),\
    \ task_id (exp9635-forward-qualification), run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS ([]),\
    \ inference_substrate (cpu_deterministic_validation_union), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: exact string current_milestone_only_v1.\n- health_run: object recording\
    \ what ran, passed, failed, timeouts, wall_time_s, and affects_gate=false.\n- honest_verdict: complete_positive_v815_forward_qualification\
    \ or complete_disqualified_v815_forward_qualification or complete_blocked_declared_gate.\n- verdict_class: positive |\
    \ null | blocked | disqualified | partial.\n- forward_validation_ready_score: integer 0/1 (1 iff all current-milestone\
    \ gating checks ran and passed, 100.0 percent owned coverage, E2E-018/021 V815 checks pass, and cold replay passes; never\
    \ depends on health_run or wall-clock timing).\n- gating_checks, owned_statement_coverage, rows, per_unit_rows, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, field_principles, current_work_receipts.\n\nRun command: python3 scripts/experiments/experiment_9635_v815_forward_qualification.py\n\
    Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9636-victris-pitmonitor-evalue-guard
  title: 'Exp9636: Advance Victris continuous self-learning to v16 with PITMonitor (2603.13156), E-Value Robustness Margins
    (2610.23746), Confounded/Batch Conformal E-Prediction (2603.11134, 2503.13050), End-to-End Conformal Calibration (2409.20534),
    and 16-Gen Conformal Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9636_v815_victris_pitmonitor_evalue_guard.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9608-victris-stability-conformal-ocrc
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9608-victris-stability-conformal-ocrc never launched across
      all 3 attempts solely because the five uncommitted V811-V812 test files timed out the 1200s sequential (-n 0) smart-subset
      pre-test. V814 clears the pre-test wall via pre-activation checkpoint hygiene and <180s owned tests, scrubs COVERAGE_*
      on every direct_consumers subprocess (closing Exp9580's sole failure), and advances Victris continuous self-learning
      to v15_exp9622 with Online Conformal Shielding under Coupled Distribution Shifts (NeurIPS 2026), Two-Sided Conformal
      Evidence Sets (2611.10335), CAELUM (2611.10738), CARM (2611.06151), TRACE (2611.34954), plus v13/v14 stability/smoothed/CA-OCRC/Blackwell-ACI/Semi-Bandit
      modules and 15-generation Conformal Elo.
    retire_if_same_verdict: true
  - experiment_id: exp9594-victris-conformal-regret-blackwell
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9594-victris-conformal-regret-blackwell never launched across 3 attempts solely because the 1200s sequential (-n
      0) smart-subset pre-test timed out on the five uncommitted V811-V812 test files left after Exp9591 Attempt 1. V813 clears
      the pre-test wall via pre-activation checkpoint hygiene and <180s owned tests, scrubs COVERAGE_* on every direct_consumers
      subprocess (closing Exp9580's sole failure), and advances Victris continuous self-learning to v14_exp9608 with Stability-Compensated
      Threshold Calibration (2611.21384), Smoothed Small-Set Conformal Testing (2611.27315), False-Abstention Control (2611.21379),
      CA-OCRC (2611.17059), Universal Delayed OCO (2610.28058), Conformal Regret Calibration (2611.11973), Blackwell-ACI (2510.15824),
      Semi-Bandit OCP (2604.17984), and 14-generation Conformal Elo.
    retire_if_same_verdict: true
  - experiment_id: exp9580-victris-optimal-alt-regret
    verdict: complete_disqualified_victris_v12_optimal_alt_regret
    addressed_by: In V811, Exp9580 (results/experiment_9580_v811_victris_optimal_alt_regret.json, sha256:2c0a5a958c1bca352214ffb1b2d7da1b6a2df33e32cce77884968dec86600d0e,
      168,152 bytes) passed all 6 algorithmic checks and 100.0 percent owned coverage (434 + 10 statements). It disqualified
      solely because validation receipt 1 (test_victris_constrained_rm_9566.py, exit=1, 25.94s) ran without scrubbing inherited
      COVERAGE_FILE/COVERAGE_RCFILE/COVERAGE_PROCESS_START env vars, contaminating crm.measure()'s <5.0 ms/tick latency window.
      Exp9594 explicitly scrubs COVERAGE_* on every direct_consumers subprocess with a permanent clean-env regression check,
      authenticates v1-v11 (ready_score==1) while recording Exp9580 (ready_score==0) honestly, and advances Victris continuous
      self-learning (FR-11) to v13_exp9594 with Conformal Regret Calibration (2611.11973), Stationarity-Based Nonconvex Regret
      (2611.27218), Blackwell-Approachable ACI (2510.15824), Adversarial Semi-Bandit OCP (2604.17984), and 13-generation Conformal
      Elo.
    retire_if_same_verdict: true
  - experiment_id: exp9482-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V804, exp9482-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap. V805 preserves V804
      byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, isolates V793-V804 with read-only root memoization
      in Exp9493, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy Control ICML 2026 Spotlight reference-policy
      likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame refinement, 2605.27482 E2-LoRA ICML 2026
      principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding payoff-guided verification allocation,
      2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann Attention Ising-coupling lead, 2608.27072
      Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9468-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V803, exp9468-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_803.json
      sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9465 could
      launch. V804 preserves V803 byte-for-byte (queue sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646,
      design sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V803 with read-only root memoization in Exp9479, closes the 4 Exp9326
      residuals in Exp9480, and integrates V804 arXiv/conference findings (2611.25981 Safe Subgame Resolving four-term safety
      certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise conformal risk control, CompCRC
      additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence + OpenReview 2026 KAN risk regimes,
      2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507 Specification-Guided Decoding,
      2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty, GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9454-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V802, exp9454-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9440-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V801, exp9440-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9426-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V800, exp9426-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9412-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V799, exp9412-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9398-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V798, exp9398-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9384-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V797, exp9384-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9370-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V796, exp9370-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9356-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V795, exp9356-victris-cfr-opponent-search never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9342-victris-cfr-opponent-search
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V794, exp9342-victris-cfr-opponent-search never executed (experiments_completed=0) because the 39-file
      uncommitted sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326
      added test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9328-victris-cfr-opponent-search
    verdict: skipped_pretests_failing
    addressed_by: Exp9328 never executed in V793 (skipped 3x on conductor pre-test failure after Exp9326 left reporting files
      mid-state; neither subgame_cfr.py nor opponent_mixture.py exists yet). Exp9342 runs on the clean V794 checkout and extends
      the 6-generation audit with NeurIPS 2026 Conformal Elo ranking intervals (arXiv:2606.13221).
    retire_if_same_verdict: true
  - experiment_id: exp9258-victris-energy-bot
    verdict: complete_blocked_arena_sim_wheel_missing
    addressed_by: Exp9258 qualified the baseline Gibbs scorer, Exp9272 qualified the EPO trainer and Gym adapter (victris_trainer_ready_score=1),
      Exp9286 qualified the K=5 ensemble calibrated selector and K=3 self-play RSI tournament (victris_selfplay_ready_score=1),
      Exp9300 qualified the fog-of-war belief tracker and online ACI conformal policy (victris_conformal_belief_ready_score=1),
      and Exp9314 qualified the multi-step TD(lambda) calibrated horizon critic, continual-calibration replay buffer, and
      replay/Bradley-Terry auditor (victris_td_calibration_ready_score=1, max_tick_ms=0.7515). Exp9328 advances further with
      real-time depth-limited CFR / regret-matching subgame search (arXiv:2605.19928, 2605.14277) leaf-evaluated by the TD(lambda)
      calibrated horizon-energy critic plus an online non-stationary opponent-mixture adapter (arXiv:2602.07205) under a strict
      sub-5ms per-tick CPU budget.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V814, Exp9622 (results/experiment_9622_v814_victris_coupled_conformal_shield.json,\
    \ sha256:cde98b72c237048704eaaddd666a346640ad863621a5edf1f8c8b21a150b4c62) PASSED cleanly on the first attempt: victris_v15_ready_score=1,\
    \ clean_env_direct_consumers_passed=True, gate_policy=current_milestone_only_v1, honest_verdict=complete_null_victris_v15_coupled_conformal_shield,\
    \ verdict_class=null (arena_sim absent offline, heldout_matches_played=0, zero fabricated matches), max_tick_ms=2.25ms\
    \ (within_1000ms_budget=True), 85 tests passed in 24.37s.\n\nNow Exp9636 advances continuous self-learning (FR-11) and\
    \ the Victris Arena Self-Improvement Floor to v16_exp9636 by integrating five verified 2025-2026 arXiv findings from the\
    \ V815 scan (research-references.md):\n1. PITMonitor Anytime-Valid Calibration Monitoring (arXiv:2603.13156, Farran et\
    \ al., Mar 2026): mixture e-process over Probability Integral Transforms (PIT) for anytime-valid calibration drift monitoring\
    \ and Bayesian changepoint localization over unbounded streams with strict Type I error control.\n2. Anytime-Valid Certification\
    \ of Robustness Margins via E-Values (arXiv:2610.23746, Trakas et al., Oct 2026): online e-value certification of unknown\
    \ closed-loop policy robustness margins under distribution shifts without i.i.d. offline calibration sets.\n3. Confounded\
    \ Conformal E-Prediction (arXiv:2603.11134, Vovk & Wang, Mar 2026) and Batch Anytime-Valid Conformal E-Prediction (arXiv:2503.13050,\
    \ Gauthier, Bach & Jordan, 2025-2026): e-value conformal decision sets robust to observed state-action confounding and\
    \ ambiguous labels.\n4. End-to-End Conformal Calibration for Optimization Under Uncertainty (arXiv:2409.20534, Yeh et\
    \ al., TMLR): decision-loss-aware calibration of uncertainty sets under coupled constraints.\n\nVALIDATION GATE POLICY\
    \ (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone,\
    \ or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend\
    \ only on checks of the code that this milestone creates or changes. Those checks include every existing test that imports\
    \ a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct\
    \ consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks,\
    \ with a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health\
    \ run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n\n- python/carnot/victris/coupled_conformal_shield.py (v15_exp9622 from Exp9622, clean-env\
    \ subprocess scrubber, 15-generation Conformal Elo)\n- tests/python/test_victris_coupled_conformal_shield_9622.py\n- results/experiment_9622_v814_victris_coupled_conformal_shield.json\n\
    - openspec/capabilities/victris-self-play/spec.md (or relevant Victris spec)\n\nTASK:\n\nExp9636: Advance Victris continuous\
    \ self-learning (FR-11) to v16_exp9636 in python/carnot/victris/pitmonitor_evalue_guard.py under gate_policy = current_milestone_only_v1.\
    \ Deliver results/experiment_9636_v815_victris_pitmonitor_evalue_guard.json.\n1. Authenticate qualified Victris lineage\
    \ (v1-v11 and v15_exp9622 with ready_score==1; record Exp9580 ready_score==0 and V812-V813 zero-execution lineage honestly\
    \ without altering prior files).\n2. Implement python/carnot/victris/pitmonitor_evalue_guard.py, scripts/experiments/experiment_9636_v815_victris_pitmonitor_evalue_guard.py,\
    \ and tests/python/test_victris_pitmonitor_evalue_guard_9636.py integrating:\n   - PITMonitor mixture e-process over PIT\
    \ values with Bayesian changepoint localization (arXiv:2603.13156)\n   - Anytime-valid e-value closed-loop robustness\
    \ margin certifier (arXiv:2610.23746)\n   - Confounded & batch anytime-valid conformal e-prediction (arXiv:2603.11134,\
    \ arXiv:2503.13050)\n   - End-to-end decision-loss-aware conformal calibration diagnostic (arXiv:2409.20534)\n   - 16-generation\
    \ Conformal Elo (v1_exp9258 through v16_exp9636) composing with v15_exp9622's coupled conformal shield.\n3. Enforce gate_policy\
    \ = current_milestone_only_v1 and timing policy:\n   - External Victris 1000 ms reply budget REMAINS A GATE (`within_1000ms_budget\
    \ == True`).\n   - Internal wall-clock timing (mean_tick_ms, p99_tick_ms, max_tick_ms, test duration) is a REPORTED MEASUREMENT\
    \ ONLY. New tests MUST NOT assert `<5ms` or any internal wall-clock bound!\n   - GATING CHECKS ONLY: run tests/python/test_victris_pitmonitor_evalue_guard_9636.py\
    \ plus every existing test importing any module created or changed by Exp9636, scoped ruff check/format, strict mypy,\
    \ spec coverage, 100.0 percent owned statement coverage (zero missing, zero excluded), and cold replay.\n   - REPOSITORY\
    \ HEALTH RUN: AFTER gating checks finish, run older Victris test suites (that do not import changed V815 modules) in a\
    \ clean-env (COVERAGE_* scrubbed) time-limited (300s cap) health_run, recording what ran, every failure, and every timeout\
    \ in required field health_run (affects_gate=false).\n4. Check optional local arena_sim wheel. If arena_sim is absent,\
    \ qualify cleanly offline with verdict_class=null, honest_verdict=complete_null_victris_v16_pitmonitor_evalue_guard, heldout_matches_played=0,\
    \ and zero fabricated matches. Never fake live matches.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every subprocess or test run, and inside long loops with 60-second heartbeats so every silence gap\
    \ stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress line between calls.\n\
    2. Update the Victris capability spec under openspec/capabilities/ with REQ-VICTRIS-9636-* and SCENARIO-VICTRIS-9636-*\
    \ requirements.\n3. Implement python/carnot/victris/pitmonitor_evalue_guard.py, scripts/experiments/experiment_9636_v815_victris_pitmonitor_evalue_guard.py,\
    \ and tests/python/test_victris_pitmonitor_evalue_guard_9636.py. Assert within_1000ms_budget == True (external Victris\
    \ reply gate) and assert ZERO internal sub-5ms or test-duration wall-clock bounds.\n4. Run all current-milestone gating\
    \ checks (owned tests + direct importers + 100.0 percent owned coverage + ruff + mypy + spec coverage + cold replay).\n\
    5. Run the clean-env 300s time-limited non-blocking health_run over older Victris tests and capture exact results in health_run\
    \ (affects_gate=false).\n6. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish\
    \ via primary_publication, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED\
    \ ARTIFACT FIELDS:\n- experiment_id (9636), milestone (2026.12.815), task_id (exp9636-victris-pitmonitor-evalue-guard),\
    \ run_date, duration_s, random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_victris_v16),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: exact string\
    \ current_milestone_only_v1.\n- health_run: object recording what ran, passed, failed, timeouts, wall_time_s, and affects_gate=false.\n\
    - honest_verdict: complete_null_victris_v16_pitmonitor_evalue_guard (offline without arena_sim) or complete_positive_victris_v16_pitmonitor_evalue_guard\
    \ (iff real arena_sim held-out win passes) or complete_disqualified_victris_v16_pitmonitor_evalue_guard.\n- verdict_class:\
    \ null | positive | disqualified | blocked | partial.\n- victris_v16_ready_score: integer 0/1 (1 iff all current-milestone\
    \ gating checks ran and passed, 100.0 percent owned coverage, within_1000ms_budget==True, and cold replay passes; never\
    \ depends on health_run or internal sub-5ms timing).\n- within_1000ms_budget (boolean gate), tick_latency_measurements\
    \ (reported mean_tick_ms, p99_tick_ms, max_tick_ms — non-gating), pitmonitor_rows, evalue_margin_rows, confounded_conformal_rows,\
    \ e2e_calibration_rows, conformal_elo_rows (16 generations v1-v16), archive_versions, arena_sim_installed, heldout_matches_played,\
    \ heldout_rows, owned_statement_coverage, rows, per_unit_rows, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ field_principles, current_work_receipts.\n\nRun command: python3 scripts/experiments/experiment_9636_v815_victris_pitmonitor_evalue_guard.py\n\
    Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9637-logit-runtime
  title: 'Exp9637: Qualify frozen Qwen3.8-27B forwards and all three shard resource budgets under current_milestone_only_v1'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9637_v815_logit_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9635-forward-qualification
    artifact_field: forward_validation_ready_score
    op: ==
    value: 1
  - upstream: exp9633-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9623-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9623-logit-runtime cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9609-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9609-logit-runtime cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9595-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9595-logit-runtime cascade-skipped after exp9591-contract and exp9593-forward-qualification retired. V813 unblocks
      Phase 1 via thin-wrapper v812_contract reuse, pre-activation checkpoint hygiene, and <180s owned tests before qualifying
      frozen unsloth/Qwen3.8-27B-GGUF forwards in Exp9609.
    retire_if_same_verdict: true
  - experiment_id: exp9581-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9581 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9567-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9567-logit-runtime cascade-skipped because exp9565-forward-qualification pre-gate blocked on
      exp9564-union-remediation (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4). Exp9578 closes
      all three Exp9564 scheduling/budget residuals and Exp9579 qualifies the three-lane clean-env union to unblock Exp9581.
    retire_if_same_verdict: true
  - experiment_id: exp9553-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V809, exp9553-logit-runtime was refused at conductor pre-gate solely because exp9551-forward-qualification
      returned forward_validation_ready_score=0 due to four mechanical union defects. In V810, Exp9564 closes all four Exp9551
      defects and Exp9565 runs the unified 8-worker LPT union to qualify forward_validation_ready_score=1 before Exp9567 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9539-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9539-logit-runtime cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9553-logit-runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9525-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9525-logit-runtime cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9511-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9511-logit-runtime cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9497-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9497-logit-runtime skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9483-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9483-logit-runtime pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9469-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9469-logit-runtime was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9455-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9455-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9441-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9441-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9427-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9427-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9413-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9413-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9399-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9399-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9385-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9385-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9371-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9371-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9357-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9357-logit-runtime never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9343-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9343-logit-runtime never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9329-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: exp9329-logit-runtime pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9343-logit-runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9301-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Exp9301 skipped in V791 after Exp9297 blocked on planner mismatch and v788 timeout; V792 Exp9311 passed
      replay_authority_ready_score=1 (14/14 shards) and V793 fixes contract parity in Exp9325 so Exp9326-Exp9327 unblock Exp9329.
    retire_if_same_verdict: true
  - experiment_id: exp9287-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9287 skipped in V790 on v788 timeout, now eliminated by Exp9311 split shards.
    retire_if_same_verdict: true
  - experiment_id: exp9273-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Exp9273 skipped in V789 because Exp9271 emitted forward_validation_ready_score=0 due to five mechanical
      shard defects. Exp9284 fixes and verifies all five defects so Exp9285 qualifies forward_validation_ready_score=1 and
      unblocks Exp9287.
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
    addressed_by: Retain prior failure. Exp9283-Exp9285 resolve contract, five measured shard defects, and complete validation
      before Exp9287 loads Qwen3.8-27B.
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
    addressed_by: Retain prior failure. Exp9287 uses teacher-forced serial and chunk128 forwards with operation-accurate model_load_no_generation
      receipts.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9301 skipped in V791 and V792 did not reach Phase 2 due to planner truncation despite
    Exp9311 passing replay_authority_ready_score=1 (14/14 shards). After Exp9633-Exp9635 qualify matching 14-task parity,
    isolated V780-V807 roots, five remediated shard defects, and the complete validation union, Exp9637 qualifies frozen unsloth/Qwen3.8-27B-GGUF
    teacher-forced forwards on GPU0 and projects all three 100-qid shard budgets. The original human panel remains exposed
    development; no independent generalization is claimed.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    POLICY UPDATE FOR SHARD FEASIBILITY: Under Validation Gate Policy Rule 3, projected shard wall-clock duration is a REPORTED
    MEASUREMENT ONLY (record projected_shard_s in shard_budget_rows). Do NOT fail shard_feasible_score or unit tests on wall-clock
    timing; gate shard_feasible_score strictly on CUDA offload health, serial-vs-chunk128 numerical parity, finite float64
    reductions, memory headroom, and free disk >= 2 GiB plus measured storage.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/embedding_runtime_9098.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9098_v776_embedding_runtime.json;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9637: Qualify frozen Qwen forwards and all three shard budgets. Deliver results/experiment_9637_v815_logit_runtime.json.
    Implement scripts/experiments/experiment_9637_v815_logit_runtime.py using existing library seams. MODEL_SPECS: [{{"hf_id":
    "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation.
    Use frozen Qwen teacher-forced forwards only; generated_tokens=0. model_load_no_generation has a 2-second floor; do not
    add token generation or duration padding.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9635 forward_validation_ready_score==1
    and Exp9633 static_methods_ready_score==1). Check imports, CPU/memory limits and private free disk (>=2 GiB). Resolve
    cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M; verify GGUF embedded tokenizer via llama.cpp (never
    AutoTokenizer), GPU0 lease, free VRAM and llama_supports_gpu_offload()==True. Pin GGUF and llama.cpp build hashes. Leave
    GPU1 untouched. Any missing resource writes terminal blocked_no_run with gate_check_summary; no download or small-model
    fallback.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9511-V812 and SCENARIO-REPORT-9511-V812, extend specs
    first, and write failing controls before code.

    4. Bind the frozen Exp9126 tokenization, Question/Answer prefix bytes, caps 256/768, full vocabulary and chunk128 protocol.
    Freeze a six-text pilot selected by text-length quantiles from the label-blind roster before model access.

    5. Verify serial versus chunk128 logit parity within atol 1e-5 / rtol 1e-4, identical token IDs, exact first-answer alignment,
    context reset, one-token answers, adjacent chunk boundaries and nonfinite-output refusal.

    6. Measure load, forward, float64 reduction, serialization, checkpoint and memory/disk costs. Project each of the three
    300-answer shards from its capped token lengths and worst observed per-token rate plus load/checkpoint overhead. Report
    each full shard wall-clock projection as a measurement only (never a pass/fail gate under current_milestone_only_v1) and
    require CUDA health, numerical parity, finite reductions, and free disk >= 2 GiB plus measured storage. Emit logit_runtime_ready_score
    and shard_feasible_score separately; generated_tokens remains 0.

    7. Run owned unit and real child-process coverage with 100 percent owned statements and zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logit_runtime_ready_score: integer 0/1; principle: Correct supported forwards and actual receipts precede collection.

    - shard_feasible_score: integer 0/1; principle: The complete planned populations must fit measured budgets.

    - runtime_reference: model/build/tokenizer hashes, prefix and role-blind pilot roster, full-vocabulary parity rows and
    actual counters; principle: A forward-only canary must be reproducible.

    - shard_budget_rows: load, tokens, worst observed rate, overhead, memory, disk and per-shard upper projection; principle:
    Feasibility includes the whole intended workload.


    V812 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9637_v815_logit_runtime.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9638-logits-a
  title: 'Exp9638: Collect complete frozen Qwen3.8-27B logit shard A (qids 0:100)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9638_v815_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9633-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9637-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9637-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9624-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9624-logits-a cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9610-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9610-logits-a cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9596-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9596-logits-a cascade-skipped behind exp9591-contract and exp9595-logit-runtime. V813 unblocks Phase 1 and Exp9609
      first.
    retire_if_same_verdict: true
  - experiment_id: exp9582-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9582 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9568-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9568-logits-a cascade-skipped solely because upstream exp9567-logit-runtime was blocked by exp9564/exp9565.
      Exp9578-Exp9579 remediate and qualify the full three-lane union to unblock Exp9581-Exp9582.
    retire_if_same_verdict: true
  - experiment_id: exp9554-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9554-logits-a cascade-skipped solely because upstream exp9553-logit-runtime pre-gate blocked
      on exp9551-forward-qualification. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9568.
    retire_if_same_verdict: true
  - experiment_id: exp9540-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9540-logits-a cascade-skipped solely because exp9535-contract disqualified on 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight 100%
      CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9554-logits-a.
    retire_if_same_verdict: true
  - experiment_id: exp9526-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9526-logits-a cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9512-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9512-logits-a cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9498-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9498-logits-a skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE memory-leak
      (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate. In V806,
      Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9484-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9484-logits-a pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9470-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9470-logits-a was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9456-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9456-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9442-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9442-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9428-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9428-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9414-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9414-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9400-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9400-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9386-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9386-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9372-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9372-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9358-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9358-logits-a never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9344-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9344-logits-a never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9330-logits-a
    verdict: blocked_upstream_retired
    addressed_by: exp9330-logits-a pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual mechanical
      defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 -> exp9344-logits-a.
    retire_if_same_verdict: true
  - experiment_id: exp9302-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Exp9302 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329
      unblock shard A.
    retire_if_same_verdict: true
  - experiment_id: exp9288-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard A never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9274-logits-a
    verdict: blocked_upstream_retired
    addressed_by: exp9274-logits-a skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes
      those defects so Exp9283-Exp9287 unblock shard A.
    retire_if_same_verdict: true
  - experiment_id: exp9260-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9260-logits-a skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9246-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9288 collects all 100 lexical qids 0:100 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards after Exp9283-Exp9287 pass.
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
    addressed_by: Retain prior failure. Exp9288 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1
      and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9184-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before
      shard A collection.
    retire_if_same_verdict: true
  - experiment_id: exp9170-logits-a
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9288 collects all 100 lexical qids 0:100 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9156-logits-a
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9288 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard A skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9633-Exp9637 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9638
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 0:100 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    POLICY UPDATE: Wall-clock timing is reported only (never asserted in tests). Process safety timeouts (3300s measurement
    stop within 4800s cap) and substrate fabrication floor (2s for model_load_no_generation) remain active.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9638: Collect complete frozen Qwen logit shard A. Deliver results/experiment_9638_v815_logits_a.json. Implement scripts/experiments/experiment_9638_v815_logits_a.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9633 source_ready_score==1, Exp9637 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9512-V812 and SCENARIO-REPORT-9512-V812, extend specs
    first, and write failing controls before code.

    4. Authenticate shard A from Exp9633: lexical qid indices 0:100, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Retain
    designated raw full-vocabulary vectors for the global first 20 lexical qids, all siblings, first 8 answer positions. Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9638_v815_logits_a/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_a_ready_score=1. Share one collector module across Exp9638,
    Exp9639 and Exp9640.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logits_a_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.

    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature
    traces to actual frozen Qwen work.

    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics
    remain independently checkable.

    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace
    evidence.


    V812 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9638_v815_logits_a.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9639-logits-b
  title: 'Exp9639: Collect complete frozen Qwen3.8-27B logit shard B (qids 100:200)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9639_v815_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9633-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9637-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9637-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9625-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9625-logits-b cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9611-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9611-logits-b cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9597-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9597-logits-b cascade-skipped behind exp9591-contract and exp9595-logit-runtime. V813 unblocks Phase 1 and Exp9609
      first.
    retire_if_same_verdict: true
  - experiment_id: exp9583-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9583 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9569-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9569-logits-b cascade-skipped solely because upstream exp9567-logit-runtime was blocked by exp9564/exp9565.
      Exp9578-Exp9579 remediate and qualify the full three-lane union to unblock Exp9581-Exp9583.
    retire_if_same_verdict: true
  - experiment_id: exp9555-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9555-logits-b cascade-skipped solely because upstream exp9553-logit-runtime pre-gate blocked
      on exp9551-forward-qualification. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9569.
    retire_if_same_verdict: true
  - experiment_id: exp9541-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9541-logits-b cascade-skipped solely because exp9535-contract disqualified on 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight 100%
      CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9555-logits-b.
    retire_if_same_verdict: true
  - experiment_id: exp9527-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9527-logits-b cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9513-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9513-logits-b cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9499-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9499-logits-b skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE memory-leak
      (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate. In V806,
      Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9485-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9485-logits-b pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9471-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9471-logits-b was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9457-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9457-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9443-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9443-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9429-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9429-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9415-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9415-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9401-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9401-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9387-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9387-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9373-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9373-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9359-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9359-logits-b never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9345-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9345-logits-b never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9331-logits-b
    verdict: blocked_upstream_retired
    addressed_by: exp9331-logits-b pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual mechanical
      defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 -> exp9345-logits-b.
    retire_if_same_verdict: true
  - experiment_id: exp9303-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Exp9303 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329
      unblock shard B.
    retire_if_same_verdict: true
  - experiment_id: exp9289-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard B never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9275-logits-b
    verdict: blocked_upstream_retired
    addressed_by: exp9275-logits-b skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes
      those defects so Exp9283-Exp9287 unblock shard B.
    retire_if_same_verdict: true
  - experiment_id: exp9261-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9261-logits-b skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9247-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9289 collects all 100 lexical qids 100:200 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards after Exp9283-Exp9287 pass.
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
    addressed_by: Retain prior failure. Exp9289 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1
      and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9185-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before
      shard B collection.
    retire_if_same_verdict: true
  - experiment_id: exp9171-logits-b
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9289 collects all 100 lexical qids 100:200 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9157-logits-b
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9289 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard B skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9633-Exp9637 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9639
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 100:200 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    POLICY UPDATE: Wall-clock timing is reported only (never asserted in tests). Process safety timeouts (3300s measurement
    stop within 4800s cap) and substrate fabrication floor (2s for model_load_no_generation) remain active.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9639: Collect complete frozen Qwen logit shard B. Deliver results/experiment_9639_v815_logits_b.json. Implement scripts/experiments/experiment_9639_v815_logits_b.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9633 source_ready_score==1, Exp9637 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9513-V812 and SCENARIO-REPORT-9513-V812, extend specs
    first, and write failing controls before code.

    4. Authenticate shard B from Exp9633: lexical qid indices 100:200, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9639_v815_logits_b/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_b_ready_score=1. Reuse the shared collector module from
    Exp9638.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logits_b_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.

    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature
    traces to actual frozen Qwen work.

    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics
    remain independently checkable.

    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace
    evidence.


    V812 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9639_v815_logits_b.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9640-logits-c
  title: 'Exp9640: Collect complete frozen Qwen3.8-27B logit shard C (qids 200:300)'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9640_v815_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9633-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9637-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9637-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9626-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9626-logits-c cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9612-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9612-logits-c cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9598-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9598-logits-c cascade-skipped behind exp9591-contract and exp9595-logit-runtime. V813 unblocks Phase 1 and Exp9609
      first.
    retire_if_same_verdict: true
  - experiment_id: exp9584-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9584 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9570-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9570-logits-c cascade-skipped solely because upstream exp9567-logit-runtime was blocked by exp9564/exp9565.
      Exp9578-Exp9579 remediate and qualify the full three-lane union to unblock Exp9581-Exp9584.
    retire_if_same_verdict: true
  - experiment_id: exp9556-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9556-logits-c cascade-skipped solely because upstream exp9553-logit-runtime pre-gate blocked
      on exp9551-forward-qualification. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9570.
    retire_if_same_verdict: true
  - experiment_id: exp9542-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9542-logits-c cascade-skipped solely because exp9535-contract disqualified on 3 uncovered Attempt-1
      CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight 100%
      CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9556-logits-c.
    retire_if_same_verdict: true
  - experiment_id: exp9528-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9528-logits-c cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9514-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9514-logits-c cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9500-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9500-logits-c skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE memory-leak
      (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate. In V806,
      Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9486-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9486-logits-c pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9472-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9472-logits-c was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9458-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9458-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9444-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9444-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9430-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9430-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9416-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9416-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9402-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9402-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9388-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9388-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9374-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9374-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9360-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9360-logits-c never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9346-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9346-logits-c never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9332-logits-c
    verdict: blocked_upstream_retired
    addressed_by: exp9332-logits-c pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual mechanical
      defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 -> exp9346-logits-c.
    retire_if_same_verdict: true
  - experiment_id: exp9304-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Exp9304 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329
      unblock shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9290-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard C never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9276-logits-c
    verdict: blocked_upstream_retired
    addressed_by: exp9276-logits-c skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes
      those defects so Exp9283-Exp9287 unblock shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9262-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9262-logits-c skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9248-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9290 collects all 100 lexical qids 200:300 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards after Exp9283-Exp9287 pass.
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
    addressed_by: Retain prior failure. Exp9290 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1
      and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9186-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before
      shard C collection.
    retire_if_same_verdict: true
  - experiment_id: exp9172-logits-c
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9290 collects all 100 lexical qids 200:300 (300 answers) using frozen Qwen3.8-27B
      teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9158-logits-c
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9290 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard C skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9633-Exp9637 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9640
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 200:300 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    POLICY UPDATE: Wall-clock timing is reported only (never asserted in tests). Process safety timeouts (3300s measurement
    stop within 4800s cap) and substrate fabrication floor (2s for model_load_no_generation) remain active.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9640: Collect complete frozen Qwen logit shard C. Deliver results/experiment_9640_v815_logits_c.json. Implement scripts/experiments/experiment_9640_v815_logits_c.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9633 source_ready_score==1, Exp9637 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9514-V812 and SCENARIO-REPORT-9514-V812, extend specs
    first, and write failing controls before code.

    4. Authenticate shard C from Exp9633: lexical qid indices 200:300, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9640_v815_logits_c/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_c_ready_score=1. Reuse the shared collector module from
    Exp9638.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - logits_c_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.

    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature
    traces to actual frozen Qwen work.

    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics
    remain independently checkable.

    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace
    evidence.


    V812 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9640_v815_logits_c.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9641-logit-admission
  title: 'Exp9641: Admit the exact 900-answer full cohort and retain separate static/online fit views'
  phase: 2
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9641_v815_logit_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9638-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9639-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9640-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9627-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9627-logit-admission cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9613-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9613-logit-admission cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9599-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9599-logit-admission cascade-skipped behind exp9596-logits-a, exp9597-logits-b, and exp9598-logits-c. V813 unblocks
      Phase 1-2 first.
    retire_if_same_verdict: true
  - experiment_id: exp9585-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9585 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9571-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9571-logit-admission cascade-skipped solely because upstream shards exp9568-exp9570 were blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9585.
    retire_if_same_verdict: true
  - experiment_id: exp9557-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9557-logit-admission cascade-skipped solely because upstream logit shards exp9554-exp9556 were
      blocked by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9571.
    retire_if_same_verdict: true
  - experiment_id: exp9543-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9543-logit-admission cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9557-logit-admission.
    retire_if_same_verdict: true
  - experiment_id: exp9529-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9529-logit-admission cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9515-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9515-logit-admission cascade-skipped after exp9507-contract disqualified solely on 2 Victris
      shards run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage
      tracing so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9501-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9501-logit-admission skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9487-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9487-logit-admission pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9473-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9473-logit-admission was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9459-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9459-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9445-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9445-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9431-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9431-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9417-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9417-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9403-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9403-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9389-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9389-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9375-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9375-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9361-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9361-logit-admission never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9347-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9347-logit-admission never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9333-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: exp9333-logit-admission pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9347-logit-admission.
    retire_if_same_verdict: true
  - experiment_id: exp9305-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Exp9305 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9332
      unblock exact 900-answer admission.
    retire_if_same_verdict: true
  - experiment_id: exp9291-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Cohort admission never executed in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9277-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Exp9277 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9288-Exp9290 feed Exp9291.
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
    addressed_by: Retain prior failure. Exp9291 retains separate static TRAIN150 and online TRAIN100 views plus token-entropy
      sequences for CES.
    retire_if_same_verdict: true
  - experiment_id: exp9159-logit-admission
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9291 cold-recomputes raw-vector statistics and verifies exact model custody hashes.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Logit admission skipped in V789 after Exp9271 failed on five mechanical shard defects.
    After Exp9638-Exp9640 collect all three 100-qid shards, Exp9641 joins the exact 900-answer / 300-qid human cohort, verifies
    raw-vector recomputation, and emits separate static and online feature views without model calls.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    POLICY UPDATE: Gating checks cover V815 admission code and direct importers only; older tests run in non-blocking time-limited
    health_run; wall-clock timing is reported only.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; results/experiment_9126_v778_logit_methods.json;
    results/experiment_9132_v778_online_methods.json

    TASK:

    Exp9641: Admit the exact full cohort and retain separate fit views. Deliver results/experiment_9641_v815_logit_admission.json.
    Implement scripts/experiments/experiment_9641_v815_logit_admission.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9638 logits_a_ready_score==1, Exp9639
    logits_b_ready_score==1, Exp9640 logits_c_ready_score==1). Distinguish missing_file, missing_field and observed zero.
    Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9515-V812 and SCENARIO-REPORT-9515-V812, extend specs
    first, and write failing controls before code.

    4. Join exactly 900 answers / 300 qids from the three disjoint 100-qid shards. Verify original TRAIN150/CAL50/TEST100
    membership, sibling order and exact model/tokenizer/build hashes. Prove equality to the original Exp9097 population. Retain
    every failed or empty slot; never select a favorable subset.

    5. Cold-recompute all retained raw-vector statistics and token indexing. Check full-vocabulary dimensions, prefix/answer
    boundary, clipping/cap accounting and chunk adjacency. Reject model-input label fields and opaque aggregate-only evidence.

    6. Emit separate static and online feature views in hashed sidecars. Static preprocessing fits TRAIN150 only; online initialization
    fits only its prescribed 100 TRAIN groups. Keep evaluator labels outside both scoring views. Retain token-entropy sequences
    in the admitted view for the frozen CES diagnostic without extra model calls.

    7. Emit admission_ready_score=1 from complete custody and parity only, independently of downstream scientific gain. Run
    owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict
    mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - admission_ready_score: integer 0/1; principle: Complete custody is not scientific benefit.

    - static_features_reference: all role-bound feature records; principle: Static fitting cannot silently alter the population.

    - online_features_reference: initial100 and stream50 roles; principle: Static150 information cannot leak into online initialization.

    - evaluator_reference: private labels plus original authority; principle: Scoring cannot observe TEST truth.

    - raw_reduction_rows: per-token parity, joins, exclusions and exact support; principle: The admission decision can be
    recomputed.


    V812 addition (non-interfering metadata): retain per-answer upper-tail token-surprise summaries from the teacher-forced
    NLL_i sequences alongside CES token-entropy sequences and GURI top-candidate token-identity summaries so Exp9643 and Exp9644
    can audit Tail-CRC (arXiv:2611.31065) without modifying frozen Exp9126 or Exp9132 primary features.


    V812 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9641_v815_logit_admission.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9642-static-energy
  title: 'Exp9642: Train the five fixed calibrated binary-energy human decision arms'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 60
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9642_v815_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9641-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9633-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9628-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9628-static-energy cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9614-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9614-static-energy cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9600-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9600-static-energy cascade-skipped behind exp9599-logit-admission and exp9591-contract. V813 unblocks Phase 1-2 first.
    retire_if_same_verdict: true
  - experiment_id: exp9586-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9586 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9572-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9572-static-energy cascade-skipped solely because upstream exp9571-logit-admission was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9586.
    retire_if_same_verdict: true
  - experiment_id: exp9558-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9558-static-energy cascade-skipped solely because upstream exp9557-logit-admission was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9572.
    retire_if_same_verdict: true
  - experiment_id: exp9544-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9544-static-energy cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9558-static-energy.
    retire_if_same_verdict: true
  - experiment_id: exp9530-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9530-static-energy cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9516-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9516-static-energy cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9502-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9502-static-energy skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9488-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9488-static-energy pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9474-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9474-static-energy was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9460-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9460-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9446-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9446-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9432-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9432-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9418-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9418-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9404-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9404-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9390-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9390-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9376-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9376-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9362-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9362-static-energy never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9348-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9348-static-energy never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9334-static-energy
    verdict: blocked_upstream_retired
    addressed_by: exp9334-static-energy pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9348-static-energy.
    retire_if_same_verdict: true
  - experiment_id: exp9292-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Exp9292 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks so Exp9325-Exp9333
      unblock static energy fitting.
    retire_if_same_verdict: true
  - experiment_id: exp9278-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Exp9278 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9291 feeds Exp9292.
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
    addressed_by: Retain prior failure. Exp9292 seals all TEST probabilities, logits and typed decisions before evaluator
      access.
    retire_if_same_verdict: true
  - experiment_id: exp9160-static-energy
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9292 runs on CPU without LLM calls once admitted features exist.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Static calibrated-decision energy training (CLAUDE.md Energy-Based Calibrated-Decision
    Training Floor) skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9641 admits the exact 900-answer
    feature views, Exp9642 fits the five frozen binary Gibbs energy arms from Exp9126 on TRAIN150, calibrates temperature
    on CAL50, and seals all TEST100 typed decisions (accept/reject/escalate) before evaluator access.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    POLICY UPDATE: Fulfills Energy-Based Calibrated-Decision Training Floor under gate_policy = current_milestone_only_v1.
    Gating checks cover V815 static-energy code and direct importers only; older tests run in non-blocking time-limited health_run;
    wall-clock timing is reported only.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9642: Train the five fixed human energy decision arms. Deliver results/experiment_9642_v815_static_energy.json. Implement
    scripts/experiments/experiment_9642_v815_static_energy.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class:
    no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9641 admission_ready_score==1 and Exp9633
    static_methods_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce
    terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9516-V812 and SCENARIO-REPORT-9516-V812, extend specs
    first, and write failing controls before code.

    4. Use the frozen seven features and five arms: prevalence, probability+length logistic, raw-energy logistic, combined
    logistic, and combined with whole-qid TRAIN donor labels. Treat each classifier as a binary Gibbs energy E(0)=0, E(1)=-theta.phi,
    p(error)=sigmoid(theta.phi). Keep original TRAIN150/CAL50/TEST100 roles, ridge 0.01, zero start, L-BFGS-B maxiter 2000,
    gtol 1e-7, ftol 1e-12, and gradient infinity norm <= 1e-6.

    5. Fit imputation and scaling on TRAIN150 only. Select CAL50 temperature over [0.5, 1, 2, 4] with ascending tie-break.
    Emit accept at p(error)<=0.1, reject at p(error)>=0.9, otherwise escalate. Retain empty-answer escalation slots. Do not
    use generator identity or evaluator masks as features.

    6. Seal all per-answer TEST probabilities, raw logits and typed decisions before evaluator access. Record actual changed
    donor-label counts rather than assuming every label changed. Emit static_predictions_ready_score=1 from completeness,
    convergence and provenance only; retain fitted parameters and transforms for Exp9645 service replay.

    7. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - static_predictions_ready_score: integer 0/1; principle: Complete null results must reach the independent audit.

    - static_prediction_reference: five arms by qid/sibling with prediction seal; principle: Every risk and coverage comparison
    uses identical units.

    - fitted_heads_reference: parameters, transforms, CAL temperatures and convergence receipts; principle: Service replay
    must use the measured policy.

    - donor_change_rows: original and permuted training-label identities; principle: An unchanged donor is not a valid information
    control.


    V812 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9642_v815_static_energy.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9643-delayed-learning
  title: 'Exp9643: Measure continuous small-energy learning with E2E-020 recovery and PITMonitor (2603.13156), E-Value Robustness
    (2610.23746), Confounded/Batch Conformal E-Prediction (2603.11134, 2503.13050), End-to-End Conformal Calibration (2409.20534),
    and OCS/CES/CAELUM/CARM/TRACE shadows'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9643_v815_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9641-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9633-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9629-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9629-delayed-learning cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test
      timeout. In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY
      (current_milestone_only_v1), unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9615-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9615-delayed-learning cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9601-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9601-delayed-learning cascade-skipped behind exp9599-logit-admission and exp9591-contract. V813 unblocks Phase 1-2
      first and adds non-interfering Stability-Compensated Threshold (2611.21384), Smoothed Small-Set Conformal (2611.27315),
      CA-OCRC (2611.17059), and Universal Delayed OCO (2610.28058) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9587-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9587 cascade-skipped behind Exp9585/Exp9579 after Exp9577 timed out on unsplit owned_tests and
      8-worker coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 and adds non-interfering Blackwell-ACI
      (2510.15824), Adversarial Semi-Bandit OCP (2604.17984), and Conformal Regret Calibration (2611.11973) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9573-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9573-delayed-learning cascade-skipped solely because upstream exp9571-logit-admission was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9587; V811 adds non-interfering
      Audit-Certified Conformal Routing (OpenReview 2026), Pooled Cost Projection (OpenReview 2026), and CRC Feasibility Bounds
      (2606.29054) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9559-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9559-delayed-learning cascade-skipped solely because upstream exp9557-logit-admission was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9573; V810 also adds non-interfering
      NP-OGD (2605.21107), OCPQ (2608.07139), and Helmholtz Free Energy (2602.19498) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9545-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9545-delayed-learning cascade-skipped behind exp9535-contract's 3-line Attempt-1 CLI coverage
      miss and Attempt-2 timeout. Exp9549 fixes CLI pre-flight coverage and LPT scheduling to unblock Exp9559, which adds
      non-interfering LEDGER (2609.06921), OCEA (2610.15011), and ORCA (2604.01170) shadows alongside MKAN (2606.17886), CompCRC
      (2611.11114), and Randomized CRC (2509.21404).
    retire_if_same_verdict: true
  - experiment_id: exp9531-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9531-delayed-learning cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9517-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9517-delayed-learning cascade-skipped after exp9507-contract disqualified solely on 2 Victris
      shards run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage
      tracing so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9503-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9503-delayed-learning skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9489-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9489-delayed-learning pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9475-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9475-delayed-learning was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9461-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9461-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9447-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9447-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9433-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9433-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9419-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9419-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9405-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9405-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9391-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9391-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9377-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9377-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9363-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9363-delayed-learning never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9349-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9349-delayed-learning never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9335-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: exp9335-delayed-learning pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9349-delayed-learning.
    retire_if_same_verdict: true
  - experiment_id: exp9293-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Exp9293 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks and adds
      non-interfering SCoRE e-value selective-risk (arXiv:2603.24704) and continual-calibration coverage-collapse/corrupted-feedback
      (arXiv:2604.23987, 2605.20515) shadow telemetry.
    retire_if_same_verdict: true
  - experiment_id: exp9279-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Exp9279 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9291 feeds Exp9293, adding non-interfering arXiv:2611.23427 stability-versus-plasticity update telemetry alongside
      Exp9225, Exp9244, and arXiv:2610.10829 shadows.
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
    addressed_by: Retain prior failure. Exp9293 runs the six frozen Exp9132 continuous-learning arms with real E2E-020 hard-exit
      recovery.
    retire_if_same_verdict: true
  - experiment_id: exp9175-delayed-learning
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9293 seals raw pre-sigmoid logits before and after every update plus shadow streams
      from Exp9225 and Exp9244.
    retire_if_same_verdict: true
  - experiment_id: exp9161-delayed-learning
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9293 preserves exact TRAIN100 initialization, CAL50 guard and untouched TEST100
      retention.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Continuous self-learning (FR-11) skipped in V789 after Exp9271 failed on five mechanical
    shard defects. Both Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693)
    are qualified. Once Exp9641 admits the exact 900-answer online feature view, Exp9643 executes the unchanged six frozen
    delayed-learning arms from Exp9132 with genuine E2E-020 hard-exit recovery, plus non-interfering Exp9225 selective-deferral,
    Exp9244 CA-OCRC capacity-constrained, arXiv:2610.10829 partial-verification label-cost, and arXiv:2611.23427 stability-versus-plasticity
    shadow streams.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    V815 NON-INTERFERING SHADOW ADDITIONS: Alongside carried OCS/CES/CAELUM/CARM/TRACE shadows, record non-interfering diagnostic
    shadows for PITMonitor calibration drift e-process (arXiv:2603.13156), anytime-valid e-value robustness margin certification
    (arXiv:2610.23746), confounded and batch conformal e-prediction (arXiv:2603.11134, arXiv:2503.13050), and end-to-end decision-loss
    conformal calibration (arXiv:2409.20534). These shadows NEVER modify the six primary delayed-learning arms or the seven
    frozen Exp9132 acceptance bounds.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/online_methods_runner_9132.py; python/carnot/memory/human_online_9099.py;
    python/carnot/reporting/conformal_risk_9244.py; tests/python/test_hard_exit_learning_qualification_8206.py; results/experiment_9132_v778_online_methods.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9643: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and
    stability-plasticity shadows. Deliver results/experiment_9643_v815_delayed_learning.json. Implement scripts/experiments/experiment_9643_v815_delayed_learning.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.


    V812 NON-INTERFERING SHADOW ADDITIONS (never alter frozen Exp9132 primary six-arm updates or CAL50 guard): (1) Gate-Localized
    Conformal Prediction (GLCP, arXiv:2607.23165) shadow weighting calibration residuals by domain/regime-gate similarity
    and recency across the ten 5-qid delayed streams; (2) CRC Feasibility Frontier (arXiv:2606.29054) shadow logging exact
    minimum-abstention floor when base risk exceeds target alpha alongside Corrupted-Feedback OCP (2605.20515) and Selective-CRC
    (2512.12844).


    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9641 admission_ready_score==1 and Exp9633
    online_methods_ready_score==1). Independently authenticate Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af)
    and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) for shadow streams; missing shadow
    authority blocks only its own shadow branch, not the primary six arms.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9517-V812 and SCENARIO-REPORT-9517-V812, extend specs
    first, and write failing controls before code.

    4. Reuse Exp9132 exactly: original 100-group initialization, ten disjoint five-qid streams from the other 50 TRAIN groups,
    CAL50 operational guard and TEST100 research retention. Fit transforms on initialization only. Keep the fixed 57-column
    cubic B-spline basis and six primary arms: frozen spline, adaptive spline, bias-only spline, adaptive linear, donor-label
    spline and temperature-only spline.

    5. Apply original AdaGrad 0.05, L2 clip 1.0, anchor 0.01, donor map and temperature bounds [log(0.5), log(4)]. Seal all
    18 sibling/arm predictions for group g before releasing g-1 labels. Guard promotion once per released qid using CAL50
    only (Brier increase <= 0.005 and classification-error increase <= 0 vs initialization). TEST100 retention never chooses
    an update.

    6. Persist predictions, parameters, accumulators, temperature, pending feedback and acknowledgments atomically. Run real
    hard-exit children at prediction fsync, feedback receipt and state replacement under E2E-020; require exact uninterrupted/resumed
    state and prediction equality.

    7. In separate non-interfering shadow copies (never writing into primary states), replay adaptive_spline and temperature_only_spline
    under (a) Exp9225 frozen selective-deferral regimes (escalation_only 0.1 < p < 0.9 and audited_deferral at alpha in [0.10,
    0.25]), (b) Exp9244 frozen CA-OCRC capacity-constrained delayed-feedback tracking (capacities C in [1, 2, 5], delays in
    [1, 3], seed 787245, IPW inclusion probabilities pi_i), (c) descriptive partial-verification label-cost accounting (arXiv:2610.10829)
    recording exact fraction of labels queried vs preserved conformal sets, and (d) descriptive stability-versus-plasticity
    update telemetry (arXiv:2611.23427) logging per-update L2 parameter shift on spline vs bias/temperature blocks paired
    with label-free retained-TEST prediction drift without inspecting TEST labels. Seal all shadow streams separately for
    Exp9644.

    8. Seal complete primary online and retention predictions including raw pre-sigmoid logits before and after every update,
    plus label-free probability-change (>=0.05) and 0.5-crossing memberships. Emit online_predictions_ready_score=1 from valid
    causal execution and recovery regardless of gain. Run 100 percent owned unit+child statement coverage with zero exclusions,
    scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - v815_evalue_shadow_summary: non-interfering PITMonitor (2603.13156), E-Value Robustness Margin (2610.23746), Confounded/Batch
    Conformal E-Prediction (2603.11134, 2503.13050), and End-to-End Conformal Calibration (2409.20534) shadow diagnostics.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - online_predictions_ready_score: integer 0/1; principle: Complete causal nulls must remain auditable.

    - online_prediction_reference: six primary arms, stream/qid/sibling order and timestamps; principle: Prediction must precede
    feedback.

    - shadow_deferral_prediction_reference: escalation_only and audited_deferral shadow streams keyed to Exp9225 seeds; principle:
    Shadow deferral streams cannot alter primary states or promotion.

    - shadow_ca_ocrc_prediction_reference: capacity-constrained C in [1, 2, 5] delayed-feedback IPW shadow streams keyed to
    Exp9244 seed 787245 plus partial-verification label-query counts (arXiv:2610.10829), stability-plasticity block-shift
    logs (arXiv:2611.23427), SCoRE generalized e-value selective-risk trajectories (arXiv:2603.24704), and coverage-collapse/corrupted-feedback
    shadow logs (arXiv:2604.23987, arXiv:2605.20515); principle: Shadow tracking cannot alter primary states or promotion.

    - retention_prediction_reference: initial and post-update TEST predictions; principle: Repeated evaluation does not create
    new independent questions.

    - raw_logit_reference: initial and per-update pre/post logits keyed by stream, released qid, update, arm, qid, sibling
    and state hash; principle: Scale diagnostics require original logits, not inversion of clipped probabilities.

    - durable_state_reference: all state, release, proposal, rejection and acknowledgment rows; principle: Learning must survive
    real process failure without data loss.

    - recovery_rows: actual exit codes, state hashes and prediction equality; principle: A simulated exception is not hard-exit
    recovery.

    Also record two strictly non-interfering V812 shadow telemetry streams alongside the existing Exp9225/Exp9244/SCoRE/p-to-e
    shadows without altering the six frozen Exp9132 primary arms or the CAL50 promotion guard: (a) a KAN-CL per-knot importance
    regularization shadow (arXiv:2605.12306) anchoring active knots of the 57-column cubic B-spline basis against catastrophic
    forgetting, and (b) a Conformal Selective Acting (CSA, arXiv:2605.20270) Ville-type e-process shadow over a fixed Bonferroni
    threshold grid for anytime-valid pathwise selective risk tracking, and (c) a dense-versus-sparse spline knot calibration
    shadow (arXiv:2503.01195, arXiv:2511.08570) tracking calibration drift across occupied versus sparse knots of the frozen
    57-column cubic B-spline basis without altering frozen knots or primary updates, (d) a KAC RBF-vs-B-spline continual classification
    head stability shadow (arXiv:2503.21076) measuring representation drift without changing primary arms, and (e) a limited-feedback
    online conformal selection shadow (arXiv:2605.14953, arXiv:2608.07139) paired with CA-OCRC (arXiv:2611.17059), (f) an
    interleaved tau-delayed ACI and Delay-to-Memory Ratio r = tau / L shadow (arXiv:2609.07251) plus a Conformalized-KAN uncertainty-interval
    shadow over the frozen 57-column cubic B-spline basis, (g) a Staggered Integral multi-step online conformal horizon shadow
    (Oct 2026) tracking coverage across staggered feedback delays, and (h) a descriptive LACE loss-adaptive capacity-expansion
    trigger diagnostic (Tathe, Mar 2026) logging domain-boundary loss deviations without altering frozen knots or primary
    Exp9132 arms.


    Also record three strictly non-interfering V812 shadow diagnostics without altering frozen 57-column cubic B-spline knots
    or Exp9132 primary arms: (i) pin Conformalized-KANs to exact arXiv:2504.15240 coverage intervals over the frozen spline
    head, (j) log a descriptive arXiv:2610.00985 spline-activation evolution spectrum across the ten 5-qid delayed streams,
    and (k) compute a non-interfering MACI multiplicative group-conditional conformal shadow (arXiv:2602.01285, ICLR 2026).


    Also record two strictly non-interfering V812 shadow diagnostics without altering frozen 57-column cubic B-spline knots
    or Exp9132 primary arms: (l) an ExAUL adversarial-bandit conformal abstention shadow (arXiv:2506.14067, NeurIPS) applying
    feedback unlocking and Regret-to-SR bounds across the ten 5-qid delayed streams, (m) a descriptive Multilevel-KAN (arXiv:2603.04827)
    spline-to-power-ReLU basis conditioning and analytical knot-refinement diagnostic, (n) a non-interfering OLCP-Hedge localized
    online conformal shadow (arXiv:2605.05497) tracking covariate-localized coverage with Hedge bandwidth aggregation across
    the ten 5-qid delayed streams, and (o) a descriptive fixed-point B-spline update-sparsity diagnostic inspired by Ultrafast
    On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056, ICML 2026).


    V803 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (p) an Anytime-Valid Conformal Risk Control (arXiv:2602.04364, NeurIPS 2026) cumulative-calibration quantile risk
    shadow across the ten 5-qid delayed streams, and (q) an Optimal Training-Conditional Regret (arXiv:2602.16537) drift-detected
    online conformal shadow evaluating stability-based regret under stream shift.


    strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged): add (r) a
    Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail token-surprise conformal risk shadow across the ten 5-qid
    delayed streams, and (s) a KAN minimax Sobolev convergence-rate (arXiv:2509.19830, ICLR 2026) and nonlinear risk operating-regime
    (OpenReview 2026) smoothness-vs-threshold diagnostic on the frozen 57-column cubic B-spline head without altering knots
    or update rules.


    V812 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (t) a Conformal Policy Control (CPC, arXiv:2603.02196, ICML 2026 Spotlight) reference-policy likelihood-ratio guard
    shadow calibrated on CAL50 over the ten 5-qid delayed streams, and (u) an Energy-Structured Low-Rank Adaptation (E2-LoRA,
    arXiv:2605.27482, ICML 2026) principal-energy subspace concentration and drift diagnostic over the 57-column cubic B-spline
    updates without altering frozen knots or update rules.


    V812 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (v) an Online Conformal Prediction with Corrupted Feedback (arXiv:2605.20515, Wang, Zecchin & Simeone 2026) residual-filter
    + active-compensation shadow across the ten 5-qid delayed streams under injected label-delay/noise masks, and (w) a Selective
    Conformal Risk Control (SCRC, arXiv:2512.12844, Xu et al. v2 2026) accepted-subset risk-control shadow paired with the
    qualified Exp9225 selective-deferral masks. Emit flushed progress lines before/after every arm and write any file >200
    lines in <=200-line chunks.


    V812 additions (strictly non-interfering diagnostic shadows; NEVER alter frozen Exp9132 primary arms, CAL50 promotion
    guard, or the seven primary acceptance bounds): add (x) a Monotonic Kolmogorov-Arnold Network (MKAN, arXiv:2606.17886,
    Krasnov et al. Jun 2026) exponential B-spline coefficient monotonicity shadow on the frozen 57-column basis comparing
    monotone-constrained vs unconstrained delayed updates, (y) a Compositional Conformal Risk Control (CompCRC, arXiv:2611.11114,
    Sun et al. Nov 2026) additive two-stage cascade risk-budget shadow (screening + delayed spline head), and (z) a Randomized
    and Bootstrapped Conformal Risk Control (arXiv:2509.21404) finite-sample threshold variance shadow alongside GLCP (2607.23165)
    and CRC Feasibility (2606.29054).



    V812 non-interfering continuous-learning shadows (preserve frozen Exp9132 six primary arms, 57-column cubic B-spline basis,
    and CAL50 promotion guard unchanged): (1) LEDGER noisy-constraint online learning shadow (arXiv:2609.06921, Aggarwal,
    Sep 2026) tracking online constraint violation and regret under noisy delayed feedback without a Slater-condition assumption;
    (2) OCEA episodic conformal cost-constrained control shadow (arXiv:2610.15011, Naram et al., Oct 2026) evaluating per-stream
    episodic accepted-risk budgets alongside CompCRC (2611.11114) and Randomized CRC (2509.21404); (3) ORCA online conformal
    reasoning calibration shadow reference (arXiv:2604.01170, COLM 2026) logging distribution-shift quantile adjustment diagnostics
    without altering frozen generator weights or primary arms.



    V812 NON-INTERFERING SHADOW ADDITIONS (descriptive only; never alter the frozen six primary Exp9132 arms, 57-column cubic
    B-spline basis, or CAL50 guard):

    - NP-OGD nested-projection constrained online learning shadow (arXiv:2605.21107, Sarkar & Sinha): track O(log T) cumulative
    constraint violation (CCV) and projected-gradient drift across the ten 5-qid streams.

    - OCPQ partial-monitoring online conformal query shadow (arXiv:2608.07139, Skalse et al.): measure label-query fraction
    vs empirical coverage under delayed feedback.

    - Helmholtz Free Energy pre-softmax conformal reweighting shadow (arXiv:2602.19498, ICLR 2026, Attar et al.): score pre-softmax
    energy -T*logsumexp(z/T) difficulty reweighting alongside softmax probability nonconformity.



    V812 NON-INTERFERING SHADOW ADDITIONS (strictly descriptive; NEVER alter the frozen six primary Exp9132 arms, CAL50 promotion
    guard, or seven-bound acceptance gate):

    - Audit-Certified Conformal Routing shadow (OpenReview 2026): log split-conformal update certification decisions across
    the ten delayed 5-qid streams alongside the unchanged CAL50 promotion guard.

    - Pooled Cost Projection (PCP) shadow (OpenReview 2026): record energy-weighted nuisance-feature efficiency diagnostics
    and pooled cost-bounded abstention rates.

    - CRC Structured-Generation Feasibility diagnostic (arXiv:2606.29054): check per-stream base error feasibility margin
    against target risk alpha without altering primary online thresholds.


    V812 NON-INTERFERING SHADOW ADDITIONS (never alter frozen Exp9132 primary six-arm updates or CAL50 guard): (1) Blackwell-Approachable
    Adaptive Conformal Inference (arXiv:2510.15824, Principato & Stoltz) two-player vector-payoff (validity + efficiency)
    shadow controller across the ten 5-qid delayed streams; (2) Adversarial Semi-Bandit Online Conformal Prediction (arXiv:2604.17984,
    Yang, Kim & Park) partial-feedback abstention shadow when labels release only on accepted/escalated queries; and (3) Conformal
    Regret Calibration / Conformal Regret Sets (arXiv:2611.11973) shadow tracking finite-sample SPO+-style decision regret
    sets without changing frozen primary promotion rules.


    V815 NON-INTERFERING SHADOW ADDITIONS: Also record descriptive non-interfering shadow tracks for Stability-Compensated
    Threshold Calibration (2611.21384), Smoothed Small-Set Conformal Testing on CAL50 (2611.27315), Capacity-Aware Delayed
    OCRC (CA-OCRC, 2611.17059), and Universal Delayed OCO (2610.28058). These shadows are strictly observational and never
    alter frozen Exp9132 primary arms, CAL50 promotion guards, or TEST100 retention.


    V815 NON-INTERFERING SHADOW ADDITIONS: Also record descriptive non-interfering shadow tracks for Online Conformal Shielding
    under Coupled Distribution Shifts (NeurIPS 2026 OpenReview), Two-Sided Conformal Evidence Sets (CES, 2611.10335), Matchability-Aware
    Conformal Prediction (CAELUM, 2611.10738), Adaptive Conformal Risk Masking (CARM, 2611.06151), and TRACE Risk-Budgeted
    Context Eviction (2611.34954). These shadows are strictly observational and never alter frozen Exp9132 primary arms, CAL50
    promotion guards, or TEST100 retention.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9643_v815_delayed_learning.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9644-decision-audit
  title: 'Exp9644: Audit primary gains, PITMonitor (2603.13156)/E-Value Margin (2610.23746)/Confounded Conformal (2603.11134,
    2503.13050)/End-to-End Calibration (2409.20534) & OCS/CES/CAELUM/CARM/TRACE slices, and post-panel NeSySy (2611.19597)/EGDR
    leads'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9644_v815_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9641-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9630-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9630-decision-audit cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9616-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9616-decision-audit cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9602-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9602-decision-audit cascade-skipped behind exp9599-logit-admission. V813 unblocks Phase 1-2 first and adds non-interfering
      2611.21384, 2611.27315, 2611.21379, 2611.17059, 2610.28058 slices plus deferred post-panel EBT Reading Difficulty (2606.23382),
      Conformal Selective Acting (2605.20270), and Constrained Decoding Taxonomy (2610.35328) leads.
    retire_if_same_verdict: true
  - experiment_id: exp9588-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9588 cascade-skipped behind Exp9585/Exp9579 after Exp9577 timed out on unsplit owned_tests and
      8-worker coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 and adds non-interfering Conformal
      Regret Calibration (2611.11973), Blackwell-ACI (2510.15824), Semi-Bandit OCP (2604.17984) audit slices and V812 deferred
      leads.
    retire_if_same_verdict: true
  - experiment_id: exp9574-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9574-decision-audit cascade-skipped solely because upstream exp9571-logit-admission was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9588; V811 adds non-interfering
      Pooled Cost Projection (OpenReview 2026), Audit-Certified Conformal Routing (OpenReview 2026), and CRC Feasibility (2606.29054)
      slices plus deferred Classical Energies (2611.17309), Retrieval-Warmed EBR (2606.26476), and EBCN (2605.00960) leads.
    retire_if_same_verdict: true
  - experiment_id: exp9560-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9560-decision-audit cascade-skipped solely because upstream exp9557-logit-admission was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9574; V810 also adds non-interfering
      Helmholtz Free Energy (2602.19498), NP-OGD (2605.21107), and OCPQ (2608.07139) slices plus Metacognitive EBM (2610.00399)
      and EBM-CoT (2511.07124) deferred leads.
    retire_if_same_verdict: true
  - experiment_id: exp9546-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9546-decision-audit cascade-skipped behind exp9535-contract's 3-line Attempt-1 CLI coverage
      miss and Attempt-2 timeout. Exp9549 unblocks Exp9560, which adds non-interfering LEDGER (2609.06921), OCEA (2610.15011),
      OpenReview CAVEAT hypothesis-space-inadequacy triage, and ORCA (2604.01170) slices plus deferred Query-Key Ensembles
      and Energy-Based Reasoners (2611.08977) notes.
    retire_if_same_verdict: true
  - experiment_id: exp9532-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9532-decision-audit cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9518-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9518-decision-audit cascade-skipped after exp9507-contract disqualified solely on 2 Victris
      shards run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage
      tracing so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9504-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9504-decision-audit skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9490-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9490-decision-audit pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9476-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9476-decision-audit was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9462-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9462-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9448-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9448-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9434-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9434-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9420-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9420-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9406-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9406-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9392-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9392-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9378-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9378-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9364-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9364-decision-audit never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9350-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9350-decision-audit never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9336-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: exp9336-decision-audit pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9350-decision-audit.
    retire_if_same_verdict: true
  - experiment_id: exp9294-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Exp9294 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks and adds
      descriptive CRC pre-deployment feasibility/phase-diagram bounds (arXiv:2606.29054) and SCoRE e-value selective-risk
      diagnostics (arXiv:2603.24704).
    retire_if_same_verdict: true
  - experiment_id: exp9280-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Exp9280 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9291-Exp9293 feed Exp9294.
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
    addressed_by: Retain prior failure. Exp9294 gates on Exp9291 admission_ready_score==1 and audits static and online branches
      independently.
    retire_if_same_verdict: true
  - experiment_id: exp9190-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9294 evaluates all original two static, seven learning, and three CES bounds without
      altering primary thresholds.
    retire_if_same_verdict: true
  - experiment_id: exp9176-decision-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 keeps exact Brier moments, gauge controls and label-ambiguity envelopes descriptive
      only.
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
    addressed_by: Retain prior failure. Exp9294 scores frozen whole-answer Qwen3.8-27B forward logits on authenticated human
      responses with matched probability+length and donor controls.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. The decision audit skipped in V789 after Exp9271 failed on five mechanical shard defects.
    Once Exp9641 admits the exact 900-answer feature views, Exp9644 independently audits Exp9642 static predictions, Exp9643
    primary and shadow online predictions, exact Brier moments, secondary CES ranking, qualified Exp9211 target-identifiability
    and label-ambiguity envelopes, qualified Exp9225 selective-deferral IPW risk and B-spline support-density calibration
    slices, qualified Exp9244 cluster-valid conformal accepted-risk bounds, CA-OCRC IPW risk, and Mycelium provenance slices,
    plus descriptive partial-verification label savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves
    (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic
    information-cost floors (arXiv:2611.20248).


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    V815 DESCRIPTIVE AUDIT ADDITIONS: Include non-interfering descriptive slices for PITMonitor (2603.13156), E-Value Robustness
    Margins (2610.23746), Confounded/Batch Conformal E-Prediction (2603.11134, 2503.13050), and End-to-End Conformal Calibration
    (2409.20534), and log NeSySy (arXiv:2611.19597, Z3/CNFgen/RC2/OMT neurosymbolic constraint benchmark) as a deferred post-panel
    reference lead. Never alter frozen primary/secondary bounds.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/human_contrast_9141.py;
    python/carnot/reporting/conformal_risk_9244.py; python/carnot/verify/restricted_decision_audit_8210.py; results/experiment_9211_v784_label_ambiguity.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9644: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification
    and rare-error bounds. Deliver results/experiment_9644_v815_decision_audit.json. Implement scripts/experiments/experiment_9644_v815_decision_audit.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.


    V812 NON-INTERFERING DIAGNOSTIC SLICES AND POST-PANEL LEADS (never alter primary two-bound or seven-bound gates): (1)
    GLCP (arXiv:2607.23165) localized regime-calibration diagnostic slice; (2) Behavioral Calibration proper-scoring abstention
    curve and threshold-compliance audit (arXiv:2512.19920 / arXiv:2609.14839); (3) CRC Feasibility & Impossibility phase
    diagram (arXiv:2606.29054: empirical Bernstein vs. e-CRC tail bounds and minimum-abstention floor); (4) Deferred post-panel
    EBM leads logged honestly as external references only: Thermodynamic Signatures (2606.19404), DiffuTruth (2602.11364),
    OpenReview 2026 Concept-Level EBM & Scalable Adversarial EBM, and HuggingFace EPPO RLHF energy-loss.


    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9641 admission_ready_score==1). Check
    Exp9642 static_predictions_ready_score and Exp9643 online_predictions_ready_score independently; audit either complete
    branch even if the other is absent or blocked. Independently authenticate Exp9211, Exp9225 and Exp9244 authorities; missing
    secondary authority blocks only its own secondary branch.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9518-V812 and SCENARIO-REPORT-9518-V812, extend specs
    first, and write failing controls before code.

    4. Recompute the original two static Brier bounds using 10000 paired TEST-qid bootstrap draws, seed 777121, tail 0.05/2,
    preserving siblings and exact-half-coverage reselection inside each draw. Require both lower bounds > 0 versus probability+length
    and donor, with no accepted-risk increase and defined accepted risk, for energy_increment_score=1. Recompute gauge controls
    (c_i=3 and c_i=3*(-1)^i) and diagnostic masks.

    5. Recompute the original five future contrasts plus two retention bounds using 10000 paired whole-stream draws, seed
    778135, tail 0.05/7. Require every future lower bound > 0, retained Brier upper <= 0.005, retained error upper <= 0, and
    exact hard-exit recovery for learning_signal_score=1. Forty future qids and 100 unique retention qids remain the effective
    supports.

    6. Compute exact population Brier moments: (mean(p)-mean(y))^2 + (sd(p)-sd(y))^2 + 2*(sd(p)*sd(y)-cov(p,y)), requiring
    identity agreement within 1e-12 without clamping roundoff, plus RMS-logit, tie-aware AUROC, Brier and class counts across
    static TEST, future groups, and retention updates.

    7. Execute the frozen CES entropy-reference diagnostic from admitted TRAIN150 A1-correct token entropies (F0 sealed before
    TEST). Compare CES AUROC against mean H, max H, and probability+length using 10000 paired TEST-qid draws, seed 782190,
    tail 0.05/3. Emit entropy_reference_complete_score and entropy_reference_signal_score separately; CES never rescues primary
    bounds.

    8. Consume qualified Exp9211 target-identifiability and exact label-ambiguity reducers, Exp9225 selective-deferral IPW
    vs naive risk and B-spline support slices, and Exp9244 qid-cluster-valid finite-sample conformal accepted-risk bounds,
    CA-OCRC IPW risk with corrupted-feedback envelopes, and Mycelium per-provenance descriptive slices. Also report descriptive
    partial-verification label-cost savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves across accept/reject/escalate
    thresholds (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error
    logarithmic information-cost work floors (arXiv:2611.20248). None of these descriptive branches may alter primary acceptance
    or promotion.

    9. Run independent row recomputation, tamper controls, 100 percent owned unit+child statement coverage with zero exclusions,
    scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    10. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - v815_audit_slices: descriptive non-interfering slices for PITMonitor (2603.13156), E-Value Margins (2610.23746), Confounded/Batch
    Conformal E-Prediction (2603.11134, 2503.13050), End-to-End Conformal Calibration (2409.20534), and deferred NeSySy (2611.19597)
    reference note.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - static_audit_complete_score: integer 0/1; principle: A complete static null is still an auditable result.

    - learning_audit_complete_score: integer 0/1; principle: A blocked static branch cannot erase eligible learning evidence.

    - energy_increment_score: integer 0/1; principle: Both original static bounds and accepted-risk requirements must pass.

    - learning_signal_score: integer 0/1; principle: All seven original bounds plus exact recovery must pass.

    - branch_outcomes: static, learning, CES, ambiguity, selective-deferral, spline-support, conformal, CA-OCRC, partial-verification,
    stability-plasticity and rare-error-bound branch verdict_class and gate_check_summary; principle: One blocked input cannot
    masquerade as a scientific null.

    - brier_components: mean_bias_squared, variance_mismatch, covariance_deficit, direct_brier, identity_residual; principle:
    Exact descriptive identities explain score changes without a new promotion threshold.

    - gauge_rows: original, constant and alternating shifts with all metrics; principle: Raw-energy sensitivity cannot be
    hidden by favorable gauge selection.

    - entropy_reference_complete_score: integer 0/1; principle: Completeness requires all three declared comparisons independently
    of a positive effect.

    - entropy_reference_signal_score: integer 0/1; principle: All three registered qid-clustered ranking bounds must exceed
    zero; this never replaces primary gates.

    - entropy_reference_rows: qid, sibling, token count, mean/max entropy, CES, comparator scores, exclusions and correlation;
    principle: Reference-distribution claims must be reproducible from individual answers.

    - label_ambiguity_rows: paired contrast, fixed support, observed-disagreement interval, missing-annotation interval and
    counts; principle: Conditional label robustness is separate from statistical confidence and primary benefit.

    - selective_deferral_audit_rows: regime, alpha, observed_fraction, naive_brier, ipw_brier, identifiability_status; principle:
    Escalation-only feedback leaves un-audited accepted drift unidentifiable.

    - spline_support_rows: stratum, count, brier, mean_bias, accepted_error; principle: Boundary clipping effects are descriptive
    and cannot refit frozen knots.

    - conformal_audit_complete_score: integer 0/1; principle: Cluster-valid conformal risk bounds, CA-OCRC IPW estimates,
    partial-verification label-cost slices, stability-plasticity slices and rare-error information bounds remain descriptive
    and cannot override primary gates.

    - conformal_risk_rows: arm, alpha_risk, accepted_qids, empirical_accepted_error, cluster_clopper_pearson_upper, cluster_evalue_upper,
    crc_feasibility_pass_2606_29054, score_evalue_selective_upper_2603_24704, provenance_slice; principle: Finite-sample risk
    guarantees require independent question-cluster denominators.

    - ca_ocrc_audit_rows: arm, capacity, delay, naive_risk, ipw_risk, corrupted_envelope_lo, corrupted_envelope_hi, partial_verification_label_fraction,
    stability_plasticity_ratio, rare_error_info_floor_nats; principle: Descriptive tracking and thermodynamic bounds never
    override primary learning bounds.

    Include descriptive V812 audit slices (strictly non-gating; never modifying frozen Exp9126/Exp9132 primary bounds) for:
    KAN-CL per-knot stability-plasticity (arXiv:2605.12306), CSA Ville e-process anytime-valid risk (arXiv:2605.20270), configuration-shift
    coverage sensitivity (arXiv:2608.01460), Density Ridge calibration-scarcity sensitivity beside CAL50 (arXiv:2606.10198),
    CAP per-instance conformal abstention utility curve across accept/reject/escalate thresholds (arXiv:2502.06884), dense-versus-sparse
    spline knot calibration audit (arXiv:2503.01195, arXiv:2511.08570), and documented post-panel Energy-Based Reasoners (arXiv:2611.08977)
    and thermodynamic free-energy / spectral-form-factor (arXiv:2606.19404) reference notes, plus descriptive V812 slices
    for KAC RBF-vs-B-spline continual head stability (arXiv:2503.21076) and limited-feedback online conformal selection (arXiv:2605.14953,
    arXiv:2608.07139), and documented post-panel reference notes for Distributional EBM structured verification (arXiv:2605.18871),
    Energy-guided Recursive Models (arXiv:2607.10128), CRV computational-graph CoT verification (arXiv:2510.09312), hidden-state
    self-verification probes (arXiv:2504.05419), Specification-Guided Generation (arXiv:2610.41511), MathConstraint (arXiv:2605.08498),
    plus descriptive V812 slices for interleaved tau-delayed ACI and Delay-to-Memory Ratio r = tau / L (arXiv:2609.07251)
    and Conformalized-KAN / SVGP-KAN uncertainty intervals, and documented post-panel reference notes for Diffusion-LM Finite-Automata
    Constrained Decoding (arXiv:2607.07026, NeurIPS 2026), Thinking Before Constraining In-Writing (arXiv:2601.07525), Thermodynamic
    Signatures of Reasoning (arXiv:2606.13455), and DiffuTruth (arXiv:2602.11287), plus V812 non-interfering descriptive slices
    for GURI gray-box token-identity hallucination detection (arXiv:2610.19996) over designated raw-vector candidate tokens,
    Geometry-Calibrated Conformal Abstention (arXiv:2604.27914), Staggered Integral multi-step online conformal horizon coverage
    (Oct 2026), and LACE loss-adaptive capacity triggers (Mar 2026), plus documented post-panel reference notes for External
    Observers cross-model span-level probing (arXiv:2610.02066), CHARM attention-graph GNNs (arXiv:2509.24770, ICLR 2026),
    Specification-Guided Generation (arXiv:2611.00843), and HardNet++/CAffNet/LNS+ConsFormer neural CSP layers.


    Also emit non-interfering V812 descriptive audit slices for MACI multiplicative group-conditional conformal calibration
    (arXiv:2602.01285, ICLR 2026), exact Conformalized-KAN intervals (arXiv:2504.15240), and KAN spline-activation evolution
    (arXiv:2610.00985), plus documented post-panel reference notes for Enoki claim/span verification (arXiv:2609.00581), EMFuse
    energy-additive policy fusion (ICLR 2026), FlowScore directed acyclic reasoning-graph auditing (ICML 2026), The Reasoning
    Trap tool-hallucination study (ACL/OpenReview 2026), GNNev incremental constraint verification (FM 2026), and Type-Constrained
    Code Generation (arXiv:2504.09246).


    Also emit non-interfering V812 descriptive audit slices (never altering frozen Exp9126/Exp9132 primary bounds) for ExAUL
    adversarial-bandit conformal abstention (arXiv:2506.14067, NeurIPS), TAPS answering-ability versus distinguishing-ability
    risk decomposition (arXiv:2610.16318), Judge-Retrieve-or-Abstain finite-sample Clopper-Pearson FDR versus escalation routing
    (arXiv:2608.17994, COLM 2026), and Multilevel-KAN spline-vs-power-ReLU conditioning (arXiv:2603.04827), plus documented
    post-panel reference notes for EBFT feature-matching energy fine-tuning (arXiv:2603.12248), LaSEr-Edit EBM span-level
    error localization (arXiv:2407.00740), and HalluScoring 2026 unseen-LLM verification (arXiv:2609.38355). Also add strictly
    non-interfering V812 descriptive slices for OLCP-Hedge localized online conformal coverage (arXiv:2605.05497), HG-CRC
    Bonferroni leaf-first hierarchical group-conditional risk control (arXiv:2607.24562), Prompt-Adaptive Conformal Factuality
    conditional coverage (arXiv:2604.13991), and UCCI isotonic calibration cost-optimal cascade routing (arXiv:2605.18796),
    plus deferred post-panel reference notes for Energy-Conserved Neural Pipelines (arXiv:2606.11341), Premise Verification
    via Retrieval-Augmented Logical Reasoning, and Frequency-Aware Attention (OpenReview 2026).


    V803 additions (strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay
    unchanged): add descriptive audit slices for Anytime-Valid Conformal Risk Control (arXiv:2602.04364, NeurIPS 2026), Optimal
    Training-Conditional Regret drift sensitivity (arXiv:2602.16537), Multiple-Testing conformal p-value hallucination score
    aggregation (arXiv:2508.18473, ACL 2026), and CLIFT compositional polarity-aware lift (arXiv:2610.06829), plus deferred
    post-panel reference notes for Reasoning as Energy Minimization over Structured Latent Trajectories (arXiv:2603.28248),
    CIRCE Constraint Intermediate Representation complexity estimation (arXiv:2610.41089), and REDE reasoning trajectory denoising
    (OpenReview 2026).


    strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay unchanged):
    add descriptive audit slices for Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail surprise risk control, CompCRC
    (Sun et al., Nov 2026) additive multi-stage cascade risk-budget decomposition, KAN Sobolev convergence and nonlinear risk
    regimes (arXiv:2509.19830, ICLR 2026; OpenReview 2026), Differentiable Coherent Factuality retention-vs-risk trade-offs
    (arXiv:2604.20098, ICML 2026), and Chance-Constrained Inference three-way Feasible/Infeasible/Undecided certification
    (arXiv:2602.01637, TMLR 2026), plus deferred post-panel reference notes for Specification-Guided Decoding (arXiv:2611.02507),
    EnFlow energy-guided flow generation (arXiv:2512.22597), An Energy-Based Perspective on ML (arXiv:2611.14383, Dai & Du),
    and EBT Reading Difficulty (Dotlacil & Takmaz, EMNLP 2026, citing 2507.02092).


    V812 additions (strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay
    unchanged): add descriptive audit slices for Conformal Policy Control (arXiv:2603.02196, ICML 2026 Spotlight) reference-policy
    likelihood-ratio risk control, E2-LoRA (arXiv:2605.27482, ICML 2026) principal-energy drift concentration, and Hybrid
    Verified Decoding (arXiv:2606.01019) payoff-guided verification-allocation cost curves, plus exact arXiv:2609.23742 constrained-decoding
    semantic-gap pin and deferred post-panel reference notes for Boltzmann Attention (arXiv:2606.12478, learnable Ising couplings),
    Fast Weight Attention for Continual Learning (arXiv:2608.27072), VERGE SMT Minimal Correction Subsets refinement (2026),
    and GraphKAN (OpenReview 2026).


    V812 additions (strictly non-interfering descriptive audit slices; frozen primary Exp9126/Exp9132 acceptance bounds stay
    unchanged): add descriptive slices for (1) Selective Conformal Risk Control (arXiv:2512.12844) accepted-subset coverage
    and risk bounds on TEST100, (2) Verify when Uncertain (arXiv:2502.15845, Xue et al. 2026) two-stage uncertainty-triggered
    escalation accuracy-vs-verification-fraction curve alongside Hybrid Verified Decoding (2606.01019), and (3) Corrupted-Feedback
    OCP (arXiv:2605.20515) sensitivity summary; record deferred post-panel reference notes for Logitext (2602.18095), CANUF
    (2601.12442), Neuro-Symbolic Compliance (2601.06181), NeuroSCA (2603.01272), Energy-Based Calibration for Implicit CoT
    (2511.07124), and OpenReview 2026 Hyper-SET / CEM. Emit flushed progress lines and write any file >200 lines in <=200-line
    chunks.


    V812 additions (strictly descriptive / non-interfering slices; never alter primary static or online acceptance bounds):
    compute (1) MKAN (arXiv:2606.17886) energy-to-error monotonicity violation rate on TEST100, (2) CompCRC (arXiv:2611.11114)
    additive multi-stage cascade risk decomposition, (3) Randomized and Bootstrapped CRC (arXiv:2509.21404) threshold-variance
    reduction summary, and (4) OpenReview 2026 Diagnostic Consensus Energy Minimization (D-CEM / CEM) premature-agreement
    harm diagnostic on sibling clusters; record deferred post-panel reference notes for Energy-Based Decoding (EBD, arXiv:2605.28020),
    Constrained Decoding: Harmful or Beneficial? (arXiv:2610.35328), NeurIPS 2026 Verify-Agents persistent constraint compliance,
    and ICLR 2026 Verifying CoT via Computational Graph (preserving generated_tokens=0 on the current human panel).



    V812 non-interfering descriptive audit slices and deferred leads (never alter frozen Exp9126/Exp9132 acceptance bounds
    or generated_tokens=0): (1) LEDGER noisy-constraint violation diagnostic slice (arXiv:2609.06921); (2) OCEA per-episode
    risk-budget compliance slice (arXiv:2610.15011) paired with CompCRC (2611.11114); (3) OpenReview 2026 CAVEAT hypothesis-space-inadequacy
    triage slice flagging qids where all candidate sibling answers fail correctness (detecting when the true hypothesis is
    absent from the candidate pool); (4) ORCA distribution-shift conformal calibration diagnostic slice (arXiv:2604.01170,
    COLM 2026); (5) Deferred post-panel white-box/decoding leads: OpenReview 2026 Query-Key Ensembles for Reasoning Verification
    (linear attention QK verification without base-weight updates), Energy-Based Reasoners (arXiv:2611.08977, Chen, Gladstone,
    Li, Ji & Du, Nov 2026), and DCCD (arXiv:2603.03305).



    V812 NON-INTERFERING AUDIT SLICES & DEFERRED POST-PANEL LEADS (descriptive only; never replace frozen primary Exp9126/Exp9132
    acceptance bounds):

    - Helmholtz Free Energy adaptive conformal slice (arXiv:2602.19498, ICLR 2026): compare pre-softmax Helmholtz free-energy
    nonconformity efficiency and difficulty adaptiveness against raw softmax sets on TEST100.

    - NP-OGD cumulative constraint violation slice (arXiv:2605.21107) and OCPQ query-rate vs coverage frontier (arXiv:2608.07139)
    over the delayed-feedback stream.

    - Log Metacognitive Reasoning in EBMs via IBLT (arXiv:2610.00399, Malloy et al.) and EBM-CoT (arXiv:2511.07124, Chen et
    al.) honestly as deferred post-panel leads (generated_tokens=0 stays unchanged).



    V812 NON-INTERFERING AUDIT SLICES & DEFERRED POST-PANEL LEADS (descriptive only; never replace frozen primary Exp9126/Exp9132
    acceptance bounds):

    - Energy-Weighted Conformal Classification & Pooled Cost Projection (OpenReview 2026): diagnose whether nuisance features
    inflate raw energy nonconformity and compare PCP cost-bounded abstention.

    - Audit-Certified Conformal Routing (OpenReview 2026) and CRC Structured-Generation Feasibility (arXiv:2606.29054): report
    descriptive stream-level routing certification and feasibility bounds.

    - Log Classical Energies Learn to Reason Faster than Looped Models (arXiv:2611.17309), Retrieval-Warmed Energy-Based Reasoning
    (arXiv:2606.26476), Energy-Based Constraint Networks (arXiv:2605.00960), Energy-Based Dynamical Models (arXiv:2604.05042),
    and Neural Convex Constraint Satisfaction (arXiv:2610.38173) honestly as deferred post-panel leads (generated_tokens=0
    stays unchanged).


    V812 NON-INTERFERING DIAGNOSTIC SLICES AND DEFERRED POST-PANEL LEADS (never alter frozen Exp9126/Exp9132 primary bounds):
    add descriptive audit slices for Conformal Regret Calibration (arXiv:2611.11973), Blackwell-Approachable ACI (arXiv:2510.15824),
    and Adversarial Semi-Bandit OCP (arXiv:2604.17984); log Uncertainty-Driven Self-Refinement of Adaptive ChebyKAN (arXiv:2610.38227),
    KAN Curse of Dimensionality and Structural Bias (arXiv:2610.21480), Closed-World Resolution Against Tool Hallucination
    (arXiv:2609.19425), An Energy-Based Perspective on Machine Learning (arXiv:2611.14383), Differentiable Conformal Training
    for LLM Reasoning Factuality (DCF, arXiv:2604.20098), and Distributional EBM for Structured LLM Reasoning (arXiv:2605.18871)
    strictly as deferred post-panel reference leads.


    V815 DESCRIPTIVE AUDIT & REFERENCE LEADS: Include descriptive non-interfering slices for Stability-Compensated Threshold
    Calibration (2611.21384), Smoothed Small-Set Conformal Testing (2611.27315), False-Abstention Control (2611.21379), CA-OCRC
    (2611.17059), and Universal Delayed OCO (2610.28058), and log deferred post-panel reference leads including EBT Reading
    Difficulty (2606.23382, EMNLP 2026), Conformal Selective Acting (2605.20270, NeurIPS 2026), Constrained Decoding Taxonomy
    (2610.35328), and Energy-Based Reasoners (2611.08977). Never alter frozen Exp9126/Exp9132 primary bounds.


    V815 DESCRIPTIVE AUDIT & REFERENCE LEADS: Include descriptive non-interfering slices for Online Conformal Shielding (NeurIPS
    2026 OpenReview), Two-Sided Conformal Evidence Sets (2611.10335), CAELUM (2611.10738), CARM (2611.06151), TRACE (2611.34954),
    Pause and Reflect CoT Conformal Aggregation (NeurIPS 2026 OpenReview), and CAP Conformalized Abstention Policies (OpenReview
    2026), and log deferred post-panel reference leads including Entropy-Gated Dynamic Rectification (EGDR, 2611.04438) and
    Inference-Time Hallucination Interventions Overview (2611.29909). Never alter frozen Exp9126/Exp9132 primary bounds.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9644_v815_decision_audit.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9645-complete-cost
  title: 'Exp9645: Measure complete raw-text and durable adaptation service costs and operation-matched hardware limits (with
    PITMonitor 2603.13156 & E-Value Margin 2610.23746 overhead, Higher-Order Ising 2504.18486/2507.23621, dirmeier/ebm, extropic-ai/codon_opt,
    and Neuromorphic/HyperIsing/KAN leads)'
  phase: 4
  track: hardware
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9645_v815_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9637-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9631-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9631-complete-cost cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9617-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9617-complete-cost cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9603-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9603-complete-cost cascade-skipped behind exp9595-logit-runtime. V813 unblocks Phase 1-2 first and adds non-interfering
      Stability-Compensated (2611.21384) and False-Abstention (2611.21379) escalation accounting plus KAN-SAs (2512.00055),
      BiKA (2602.23455), Quantum Ising Otto (2611.08025), 1M p-bit Multi-FPGA (2606.25313), and Parallel Inertia PIM (2604.17109)
      hardware leads.
    retire_if_same_verdict: true
  - experiment_id: exp9589-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9589 cascade-skipped behind Exp9581/Exp9579 after Exp9577 timed out on unsplit owned_tests and
      8-worker coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 and adds Semi-Bandit OCP (2604.17984)/Blackwell-ACI
      (2510.15824) escalation cost accounting and V812 FPGA/Rust/JAX hardware leads.
    retire_if_same_verdict: true
  - experiment_id: exp9575-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9575-complete-cost cascade-skipped solely because upstream exp9567-logit-runtime was blocked
      by exp9564/exp9565. Exp9578-Exp9579 remediate and qualify the full union to unblock Exp9581-Exp9589; V811 adds Pooled
      Cost Projection (OpenReview 2026) escalation-cost accounting and FuncCode (2609.26067) / multi-FPGA 6,400-spin / Versal
      20ns Ising / discopt external leads.
    retire_if_same_verdict: true
  - experiment_id: exp9561-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V809, exp9561-complete-cost cascade-skipped solely because upstream exp9553-logit-runtime was blocked
      by exp9551. Exp9564-Exp9565 remediate and qualify the full union to unblock Exp9567-Exp9575; V810 also adds OCPQ (2608.07139)
      query-escalation cost accounting and QuantKAN (2606.03345) / Hardware-Oriented KAN Complexity (2604.03345) / Analogue
      RNPU KAN (2602.07518) external leads.
    retire_if_same_verdict: true
  - experiment_id: exp9547-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9547-complete-cost cascade-skipped behind exp9535-contract's 3-line Attempt-1 CLI coverage miss
      and Attempt-2 timeout. Exp9549 unblocks Exp9561, which retains complete raw-text and durable adaptation timing plus
      CompCRC/OCEA two-stage escalation amortized cost and 2512.18921 division-free FPGA KAN / AndresCdo/kan-rust / stergiosba/kanx
      external operation-mapping leads.
    retire_if_same_verdict: true
  - experiment_id: exp9533-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9533-complete-cost cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9519-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9519-complete-cost cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
  - experiment_id: exp9505-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V805, exp9505-complete-cost skipped on retired upstream after Exp9493 disqualified on the _YAML_CACHE
      memory-leak (+541..+957MB) and mutable-cache bug across 8 historical consumer shards and Exp9494 was refused at pre-gate.
      In V806, Exp9507 repairs both defects first, unblocking Exp9508, Exp9509, and the complete frozen Qwen3.8-27B human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9491-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V804, exp9491-complete-cost pre-emptively gate-skipped (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) after ungated upstream Exp9479 hit the 1200s
      sequential (-n 0) smart-subset pre-test cap (36 uncommitted V789-V793 test files from HEAD ca5b54da3a). V805 preserves
      V804 byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, lands read-only root memoization in Exp9493,
      closes the 4 Exp9326 residuals in Exp9494, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy
      Control ICML 2026 Spotlight reference-policy likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame
      refinement, 2605.27482 E2-LoRA ICML 2026 principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding
      payoff-guided verification allocation, 2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann
      Attention Ising-coupling lead, 2608.27072 Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and
      ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9477-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V803, exp9477-complete-cost was pre-emptively skipped (blocked_upstream_retired, experiments_completed=0,
      results/operational_retro_2026_11_803.json sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc)
      because upstream Exp9465 never executed behind the 1200s uncommitted smart-subset pre-test wall (HEAD ca5b54da3a). V804
      preserves V803 byte-for-byte, flags operator pre-test checkpoint relief before activation, isolates V793-V803 with read-only
      root memoization in Exp9479, closes the 4 Exp9326 residuals in Exp9480, and integrates V804 findings (2611.25981 Safe
      Subgame Resolving four-term safety certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise
      conformal risk control, CompCRC additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence
      + OpenReview 2026 KAN risk regimes, 2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507
      Specification-Guided Decoding, 2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty,
      GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9463-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V802, exp9463-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9449-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V801, exp9449-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9435-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V800, exp9435-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9421-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V799, exp9421-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9407-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V798, exp9407-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9393-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V797, exp9393-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9379-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V796, exp9379-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9365-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V795, exp9365-complete-cost never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9351-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V794, exp9351-complete-cost never executed (experiments_completed=0) because the 39-file uncommitted
      sequential (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added
      test_v793_validation_remediation_9326.py, and generation 793 was not yet isolated in historical_contract_inputs.py.
      V795 preserves V794 bytes, isolates generation 793 plus read-only root memoization in Exp9353, closes the 4 Exp9326
      residuals in Exp9354, and integrates V795 arXiv findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404,
      2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9337-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: exp9337-complete-cost pre-emptively gate-blocked in V793 solely because Exp9326 disqualified on 4 residual
      mechanical defects (after passing 12/13 Exp9271 shards). V794 Exp9340 closes all 4 residuals and unblocks Exp9341 ->
      exp9351-complete-cost.
    retire_if_same_verdict: true
  - experiment_id: exp9295-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Exp9295 skipped in V790 and V791/V792 truncated before Phase 4; V793 emits all 14 matching tasks and records
      V793 hardware leads (arXiv:2608.00859 SparseKAN, 2512.18921 FPGA KAN, 2508.17440 k-local Ising/KAN, AndresCdo/kan-rust,
      FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine) as future operation-mapping leads.
    retire_if_same_verdict: true
  - experiment_id: exp9281-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Exp9281 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects
      so Exp9287 unblocks Exp9295.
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
    addressed_by: Retain prior failure. Exp9295 times cold/warm raw-text forwards, durable updates, guards and recovery with
      honest Amdahl operation mapping.
    retire_if_same_verdict: true
  - experiment_id: exp9177-complete-cost
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9295 preserves KV260 k_max<=5, PolarFire CPU, and GateMate JTAG limits without
      repeated identical board probes.
    retire_if_same_verdict: true
  - experiment_id: exp9164-complete-cost
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9295 maps measured component fractions against CPU, GPU and future KAN/Ising/thermodynamic/FPGA/TSU
      kernels.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\nWork in {project_root} on {date}. Complete-service cost measurement skipped in V789 after Exp9271 failed\
    \ on five mechanical shard defects. After Exp9637 qualifies frozen unsloth/Qwen3.8-27B-GGUF forwards on GPU0, Exp9645\
    \ times every eligible raw-text verification and durable continuous-learning service end-to-end and maps measured nonoverlapping\
    \ component fractions to actual supported hardware operations (preserving KV260 k_max<=5, PolarFire CPU, GateMate JTAG\
    \ blocker, and V789/V793 literature leads: 2611.20248 Logarithmic Thermodynamic Cost, 2611.08072 Coupled Ising Curvature,\
    \ NoahBSchwartz/Optimal_KAN_Abstractions, d2k-daniel/KAN_Analysis, zachbe/digial-ising, 2512.12850 KANELÉ LUT-KAN FPGA,\
    \ 2607.00170 Scaling Up Thermodynamic AI, 2610.03972 Ising Machines Review, 2609.15439 Online Local Thermodynamic Learning,\
    \ 2611.17309 CRAM, Extropic Z1/XTR-0/CHIPS LOI, and 2602.23455 BiKA multiply-free comparator+accumulator FPGA KAN, 2604.03345\
    \ KAN RM/BOPs/NABS complexity, multi-FPGA million-p-bit boundary exchange, Snowball dual-mode MCMC FPGA Ising, VlaDexa/burn-efficient-kan,\
    \ tchaumeny/RustIsing, GreatDrake/jem-jax, higher-order multi-state FPGA Ising multiplexers with parallel tempering, multi-FPGA\
    \ million-p-bit networks, cryptopatrick/jax-rs, and jeertmans/extending-jax — ICCAD FPGA-ASIC Ising orchestration co-design,\
    \ KANELÉ FPGA '26 LUT-KAN (arXiv:2512.12850), remigenet/TKAN JAX backend, and Extropic Z1 Stick/Card specs — plus Anechoic\
    \ Onsager-corrected sub-0.1 ms Alveo V80 FPGA dense Max-Cut (arXiv:2610.13368), Scaling Up Thermodynamic AI Models (arXiv:2607.00170),\
    \ Probabilistic Algorithms for Ising Machines (arXiv:2610.03972, Nature Reviews EE), speed1313/jaxkan, and Extropic $75M\
    \ CHIPS R&D LOI CMOS TSU fabrication — plus V799 hardware leads: Programmable Probabilistic Computer with 1,000,000 p-bits\
    \ multi-FPGA network (arXiv:2606.25313), Thermodynamic Kolmogorov-Arnold Model T-KAM exact inverse-transform sampling\
    \ (arXiv:2507.02701), FPGA-ASIC Ising orchestration co-design (arXiv:2602.15985), and Logical Intelligence Kona 1.0 +\
    \ Aleph orchestration framework — logged strictly as external leads with zero local FPGA/TSU timing or speedup claims).\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\nV815 COST & EXTERNAL HARDWARE LEADS: Account for PITMonitor (2603.13156) and E-Value Robustness\
    \ Margin (2610.23746) monitoring overhead alongside OCS/CES/TRACE, and record Higher-Order Ising Machines (arXiv:2504.18486,\
    \ arXiv:2507.23621), dirmeier/ebm (Flax/NNX Langevin EBM), and extropic-ai/codon_opt (JAX Potts/Ising thermodynamic hardware\
    \ co-design) alongside carried external hardware leads with zero local FPGA or TSU speedup claims. Remember wall-clock\
    \ timing is reported only (never a pass/fail assertion in tests).\n\nEXISTING CODE TO READ FIRST:\nresearch-references.md\
    \ (V815 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md;\
    \ ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py;\
    \ python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/complete_cost_9150.py; python/carnot/reporting/online_methods_9132.py;\
    \ research-hardware-wishlist.md; ops/known-issues.md\nTASK:\nExp9645: Measure complete service costs and operation-matched\
    \ hardware limits. Deliver results/experiment_9645_v815_complete_cost.json. Implement scripts/experiments/experiment_9645_v815_complete_cost.py\
    \ using existing library seams. MODEL_SPECS: [{{\"hf_id\": \"unsloth/Qwen3.8-27B-GGUF\", \"quantization\": \"Q4_K_M\"\
    }}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.\n\
    \nV812 EXTERNAL HARDWARE OPERATION-MAPPING LEADS (honest reference-only boundary; zero local FPGA/TSU/GPU-CFR speedup\
    \ claims): log Kolmogorov-Arnold Reservoir Computing (KARC, arXiv:2606.19984), KANELÉ FPGA LUT spline evaluation (2512.12850),\
    \ concurrent FPGA KAN Newton-Kaczmarz training (2512.18921), 1M p-bit networked multi-FPGA Ising (2606.25313), Scaling\
    \ Up Thermodynamic AI (2607.00170), Probabilistic Algorithms for Ising Machines (2610.03972), and GitHub JAX EBM/Ising\
    \ repos bhoov/barebones-hamux and therooler/dwave_vmc.\n\nCONCRETE STEPS:\n1. Emit a flushed progress line at each phase\
    \ boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside\
    \ long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds.\
    \ Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls.\
    \ Never use one huge tool call.\n2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9637\
    \ logit_runtime_ready_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify\
    \ GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing\
    \ resources write terminal blocked_no_run with gate_check_summary.\n3. Before implementation inspect callers with rg.\
    \ Confirm REQ-REPORT-9519-V812 and SCENARIO-REPORT-9519-V812, extend specs first, and write failing controls before code.\n\
    4. Inventory exact source, admission, static (Exp9642) and online (Exp9643) readiness. Measure each eligible service independently;\
    \ scientific benefit is not a timing prerequisite. If no service is eligible, write terminal blocked evidence with exact\
    \ gate_check_summary.\n5. Use original first 20 TEST qids / all 60 siblings, three fresh processes, and order seed 776108.\
    \ Match scientific probabilities within atol 1e-5 / rtol 1e-4 and typed decisions exactly. Separate cold load, warm uncached\
    \ raw-text verification, and cached-feature head timing, including tokenization, GPU forwards, transfers, float64 statistics,\
    \ transforms, scores and serialization.\n6. For available online service, time initialization, proposals, all CAL guard\
    \ scans, rejected updates, atomic write/fsync, acknowledgment, final drain, and E2E-020 recovery across all six arms.\
    \ Preserve censored units and complete denominators.\n7. Map measured nonoverlapping component fractions to CPU, GPU,\
    \ and future native/FPGA/TSU kernels. Compute Amdahl ceilings 1/(1-f) from actual measured fractions only (noting f>=0.99\
    \ for 100x and f>=0.90 for 10x; unknown fractions stay unknown). Preserve KV260 k_max<=5 Ising fabric boundary, PolarFire\
    \ Linux CPU boundary, and GateMate unchanged physical/JTAG 0xffffffff blocker (no repeated identical probe). Record 2611.20248,\
    \ 2611.08072, Optimal_KAN_Abstractions, KAN_Analysis, digial-ising, 2512.12850, 2607.00170, 2610.03972, 2609.15439, 2611.17309,\
    \ 2608.00859 (SparseKAN ZCU104), 2512.18921 (Concurrent FPGA KAN), 2508.17440 (k-local Ising/KAN), AndresCdo/kan-rust,\
    \ FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine, and Extropic Z1/XTR-0 honestly as future operation-mapping leads only,\
    \ never as local measurements or speedup claims.\n8. Run owned unit and child-process coverage at 100 percent statements\
    \ with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021\
    \ checks.\n9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800\
    \ seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict\
    \ with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and\
    \ ops/changelog.md. Do not activate a queue or publish externally.\nREQUIRED ARTIFACT FIELDS:\n- gate_policy: exact string\
    \ current_milestone_only_v1; principle: Every artifact reporting a readiness score declares its governing gate policy.\n\
    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit\
    \ (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly\
    \ and never change a gate, verdict, or score.\n- v815_monitoring_cost_and_hardware_leads: measured PITMonitor/E-Value\
    \ monitoring overhead plus external Higher-Order Ising (2504.18486, 2507.23621), dirmeier/ebm, and extropic-ai/codon_opt\
    \ leads (zero local speedup claims).\n- honest_verdict: complete_* for terminal outcomes; partial_* only for retryable\
    \ owned work; principle: A terminal prefix must agree with its verdict class.\n- verdict_class: positive | circular_positive\
    \ | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only\
    \ unfinished owned work is partial.\n- gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected,\
    \ observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed\
    \ zero.\n- preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot\
    \ produce invented measurements.\n- rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator,\
    \ denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from\
    \ their independent units.\n- sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups;\
    \ principle: Siblings and repeated retention do not multiply independent sample size.\n- verifier_is_oracle: boolean;\
    \ principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.\n-\
    \ claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and\
    \ fixtures cannot close the independent-verifier gaps.\n- MODEL_SPECS: actual requested list and invocation status; principle:\
    \ An upstream model reference is not current model work.\n- inference_substrate_class: actual class and requested_inference_substrate_class;\
    \ principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.\n- inference_substrate:\
    \ operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence\
    \ requirements.\n- model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls,\
    \ generated_tokens; principle: Counters must agree with actual operation-specific receipts.\n- duration_s: measured wall\
    \ time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.\n- random_seed: fixed before\
    \ outcomes; principle: A frozen seed permits replay without favorable seed selection.\n- reproducibility_checksum: inputs\
    \ and configuration digest; principle: Changed inputs cannot pass as the original experiment.\n- source_references: original\
    \ producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.\n- code_config_hashes:\
    \ owned implementation, tests and configuration; principle: Validation qualifies the executed revision.\n- current_work_receipts:\
    \ operation-specific records; principle: Historical receipts cannot certify current inference.\n- validation_receipts:\
    \ commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.\n\
    - required_checks_passed: boolean; principle: Readiness requires every affected check.\n- acceptance_gates: fixed conditions,\
    \ each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.\n- cost_inventory_ready_score:\
    \ integer 0/1; principle: Complete availability accounting survives upstream failure.\n- service_cost_ready_score: integer\
    \ 0/1; principle: Whole raw-text service requires actual matched outputs and complete clocks.\n- adaptation_cost_ready_score:\
    \ integer 0/1; principle: Durable guard and feedback work belongs in learning cost.\n- cost_rows: unit, arm, cold/warm\
    \ boundary, component clocks, complete clock and censor reason; principle: A head-only speedup cannot stand in for end-to-end\
    \ benefit.\n- hardware_operation_rows: actual supported operation, measured fraction, Amdahl ceiling or unavailable reason;\
    \ principle: Hardware recommendations require matching work.\n\nAlso record V800/V801 external sampling leads honestly\
    \ (zero local FPGA/TSU speedup claims): Multilevel Generative Ising Samplers (arXiv:2503.08918) and Discrete Flow Matching\
    \ for Ising Spin States (arXiv:2503.08063) for critical slowing-down tau_int mitigation, plus dcharlot-physicalai-bmi/ferrotherm\
    \ (pure-Rust block-Gibbs/PT Ising) and remigenet/KAMoE (JAX KAN MoE) plus V802 external operation-mapping leads (zero\
    \ local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056, ICML\
    \ 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog Ising machine (arXiv:2602.05595), UCCI cost-optimal\
    \ cascade routing escalation-cost model (arXiv:2605.18796), Extropic Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical\
    \ Intelligence Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU, and GateMate 0xffffffff.\n\nAlso record V800/V801\
    \ external sampling leads honestly (zero local FPGA/TSU speedup claims): IsingFormer learned parallel-tempering proposals\
    \ (arXiv:2509.23043), Unified Performance-Cost Landscape of Parallel p-bit Ising Machines Based on Update Dynamics (arXiv:2604.01564),\
    \ Extropic Z1T hardware-software co-design for sparse TSU networks, uulm-mrm/energy-flow-classifier (EBM + Flow Matching),\
    \ and edisanch/extropic-thrml-exploration (JAX block-Gibbs Ising + THRML) plus V802 external operation-mapping leads (zero\
    \ local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056, ICML\
    \ 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog Ising machine (arXiv:2602.05595), UCCI cost-optimal\
    \ cascade routing escalation-cost model (arXiv:2605.18796), Extropic Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical\
    \ Intelligence Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU, and GateMate 0xffffffff.\n\nV803 external hardware\
    \ leads (strictly external leads; zero local FPGA/TSU speedup claims): log Online Local Learning for Generative Thermodynamic\
    \ Computing (arXiv:2609.15439, local Onsager-Machlup per-step coupling updates), A Computational Phase Transition for\
    \ Learning-to-Sample from Ising Models (arXiv:2605.24752, spectral threshold), Probabilistic Computers for Neural Quantum\
    \ States (arXiv:2512.24558, multi-FPGA sparse Boltzmann dual-sampling), peapods (arXiv:2602.19045, Rust finite-size-scaling\
    \ Ising), lockwo/isax, Sony/energy-transformer, and Dicklesworthstone/frankenjax beside KV260 (k_max<=5), PolarFire CPU,\
    \ and GateMate 0xffffffff.\n\n (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log GPU-CFR (Boning\
    \ Li & Longbo Huang, Sep 2026, static-dataflow CUDA-graph compiled CFR) and cpennetier/spectral-graph-diffusion (GitHub,\
    \ JAX/Flax denoiser paired with native Rust/PyO3 spectral verifier) alongside Extropic Z1/Z1T (269,568 p-bits, 16-neighbor\
    \ chromatic Gibbs, heterogeneous decode disaggregation) and Logical Intelligence Kona 1.0 + Aleph.\n\nV812 external hardware\
    \ and architecture leads (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log Hybrid Verified Decoding\
    \ (arXiv:2606.01019) payoff-guided verification-allocation cost model, Boltzmann Attention (arXiv:2606.12478) learnable\
    \ Ising-coupling hardware mapping, ucla-mobility/EnerGS (ICML 2026), Extropic Z1/Z1 Thermo Compute Stick (>500k p-bits\
    \ M.2)/Z1 Accelerator Card (>4M p-bits PCIe)/Z1T heterogeneous classical-thermo transformer pipeline, and Logical Intelligence\
    \ Kona 1.0 + Aleph Lean 4 formal verification (>99% PutnamBench; ArkLib zkEVM libraries) beside KV260 (k_max<=5), PolarFire\
    \ CPU, and GateMate 0xffffffff.\n\nV812 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU,\
    \ or GPU-CFR speedup claims): compute non-interfering two-stage escalation amortized cost from Verify when Uncertain (arXiv:2502.15845)\
    \ alongside Hybrid Verified Decoding (2606.01019), and log Parallelizing CFR (arXiv:2605.14277, Kim & Sandholm 2026) matrix-CFR,\
    \ GreatDrake/jem-jax, Extropic Z1/Z1T, and Logical Intelligence Kona 1.0/Aleph strictly as external operation-mapping\
    \ leads. Emit flushed progress lines before/after every process timing run and write any file >200 lines in <=200-line\
    \ chunks.\n\nV812 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU, CIM, or GPU-CFR speedup\
    \ claims): pair CompCRC (arXiv:2611.11114) additive stage-wise risk allocation with Verify when Uncertain (arXiv:2502.15845)\
    \ in the non-interfering two-stage escalation amortized cost table, and log Parallel-Tempering SNN CSP Solvers (arXiv:2607.08897),\
    \ Coherent Ising Machine EBM Training (arXiv:2606.09117), VlaDexa/burn-efficient-kan (pure-Rust Burn KAN), srigas/jaxKAN,\
    \ bhoov/barebones-hamux, therooler/dwave_vmc, Extropic Z1/Z1T/Torx/Thermalizers, and Logical Intelligence Kona 1.0/Aleph\
    \ strictly as external operation-mapping leads.\n\n\nV812 cost & hardware operation-mapping additions (zero local FPGA,\
    \ TSU, or CIM speedup claims): (1) Pair OCEA episodic cost budgets (arXiv:2610.15011) with CompCRC (arXiv:2611.11114)\
    \ and Verify-When-Uncertain (arXiv:2502.15845) for non-interfering two-stage escalation amortized latency accounting;\
    \ (2) Record Polar & Poluektov (arXiv:2512.18921) division-free Newton-Kaczmarz FPGA KAN updates and disjoint-dataset\
    \ concurrent merging, AndresCdo/kan-rust (correctness-first fixed-grid cubic B-spline Rust KAN with versioned JSON persistence),\
    \ and stergiosba/kanx (Equinox/JAX fast KAN) strictly as external operation-mapping leads alongside VlaDexa/burn-efficient-kan,\
    \ srigas/jaxKAN, PT-SNN CSP (2607.08897), CIM-EBM (2606.09117), Extropic Z1/Z1T/thrml, and Logical Intelligence Kona 1.0/Aleph.\n\
    \n\nV812 ESCALATION-COST & HARDWARE OPERATION-MAPPING LEADS (external references only; zero local FPGA, TSU, or analogue\
    \ speedup claims):\n- Pair OCPQ partial-monitoring query rate (arXiv:2608.07139) with OCEA (arXiv:2610.15011) and CompCRC\
    \ (arXiv:2611.11114) in non-interfering two-stage escalation amortized-cost accounting.\n- Map measured Carnot spline/energy\
    \ operation counts against QuantKAN (arXiv:2606.03345), Hardware-Oriented KAN Inference Complexity formulae (arXiv:2604.03345,\
    \ Khalid et al.: Real Multiplications, BitOps, Additions/Bit-Shifts), and Physical Analogue KANs via RNPUs (arXiv:2602.07518)\
    \ as external leads.\n\n\nV812 ESCALATION-COST & HARDWARE OPERATION-MAPPING LEADS (external references only; zero local\
    \ FPGA, TSU, or analogue speedup claims):\n- Pair Pooled Cost Projection (PCP, OpenReview 2026) with OCPQ (arXiv:2608.07139),\
    \ OCEA (arXiv:2610.15011), and CompCRC (arXiv:2611.11114) in non-interfering amortized escalation-cost accounting.\n-\
    \ Map measured Carnot spline/energy operation counts against FuncCode function-space FPGA KAN codebook compression (arXiv:2609.26067),\
    \ QuantKAN (arXiv:2511.18689 / 2606.03345), Hardware KAN Complexity (arXiv:2604.03345), multi-FPGA 6,400-spin probabilistic\
    \ computers, AMD Versal 20ns higher-order Ising machines, and Rust/JAX discopt + ferrotherm + burn-efficient-kan as external\
    \ leads.\n\nV812 ESCALATION COST AND EXTERNAL HARDWARE LEADS (external leads only; zero local FPGA/TSU speedup claims):\
    \ pair Adversarial Semi-Bandit OCP (arXiv:2604.17984) and Blackwell-Approachable ACI (arXiv:2510.15824) with PCP/OCPQ/OCEA/CompCRC\
    \ for non-interfering amortized escalation cost, and record measured Carnot spline/energy operation counts against KANELÉ\
    \ LUT-KAN (arXiv:2512.12850, Best Paper FPGA '26, Duchstf/KANELE), Uncertainty-Driven Adaptive ChebyKAN (arXiv:2610.38227),\
    \ KAN Structural Bias (arXiv:2610.21480), FuncCode (arXiv:2609.26067), QuantKAN (2510.19105/2606.03345), jackbmontgomery/rust-jax-ffi,\
    \ jeertmans/extending-jax, and samitbasu/rust-hdl (rhdl) as external leads.\n\nV815 ESCALATION & EXTERNAL HARDWARE LEADS:\
    \ Include non-interfering escalation cost accounting for Stability-Compensated Thresholds (2611.21384) and False-Abstention\
    \ Control (2611.21379), and log external operation-mapping leads KAN-SAs (2512.00055, DATE 2026), BiKA (2602.23455, ISQED),\
    \ Quantum Ising Otto Engine (2611.08025), 1M p-bit Multi-FPGA (2606.25313), Parallel Inertia PIM (2604.17109), tchaumeny/RustIsing,\
    \ wwillchen/ebr, and cryptopatrick/jax-rs with zero local FPGA, TSU, or analogue speedup claims.\n\nV815 ESCALATION &\
    \ EXTERNAL HARDWARE LEADS: Include non-interfering escalation and eviction cost accounting for Online Conformal Shielding\
    \ (NeurIPS 2026), Two-Sided Conformal Evidence Sets (2611.10335), and TRACE (2611.34954), and log external hardware/modeling\
    \ operation-mapping leads Compiling Constraints into Neuromorphic Ising Machines (Ahsan & Chakrabartty, Nov 2026), HyperIsing\
    \ Binary EBM Hypernetworks (Cabrera Carpio et al., Nov 2026), Constitutive KANs (2611.26528), KANHard (<=6-bit piecewise-linear\
    \ KAN), Extropic Z1 Stick/Card/Z1T ($75M CHIPS intent), and Logical Intelligence Aleph Prover (Lean 4) with zero local\
    \ FPGA, TSU, or quantum-annealer speedup claims.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1\
    \ .venv/bin/python -u scripts/experiments/experiment_9645_v815_complete_cost.py --date {date}\n\nDo NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9646-capstone
  title: 'Exp9646: Reconcile fourteen V815 outcomes under current_milestone_only_v1, preserve V789-V814 lineage, enforce <10
    MB sidecar compactness, and freeze exact continuation boundaries'
  phase: 4
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.12.815
  deliverable: results/experiment_9646_v815_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9632-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V814, Exp9632 (sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c) succeeded cleanly
      (reconciliation_ready_score=1, gate_policy=current_milestone_only_v1) and honestly recorded complete_blocked_declared_gate
      because Exp9619 had pre-test-skipped before the 2026-11-30 .git/index.lock unblock. In V815, Exp9633-Exp9635 run natively
      under current_milestone_only_v1 on the unblocked checkout and Exp9646 reconciles all 14 V815 outcomes with max_turns=50
      and preserved V789-V814 lineage.
    retire_if_same_verdict: true
  - experiment_id: exp9618-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9618-capstone never launched across all 3 attempts because
      the five uncommitted V811-V812 test files timed out the 1200s sequential (-n 0) smart-subset pre-test. V814 clears the
      pre-test wall via pre-activation checkpoint hygiene, keeps test_v814_capstone_9632.py <180s sequential (-n 0), preserves
      V789-V813 lineage byte-for-byte (explicitly recording V813 experiments_completed=0 and timing_integrity_mismatch=true),
      and keeps primary JSON strictly <10 MB via hashed compact sidecars.
    retire_if_same_verdict: true
  - experiment_id: exp9604-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9604-capstone never launched across 3 attempts solely because the 1200s sequential (-n 0) smart-subset pre-test timed
      out on the five uncommitted V811-V812 test files left after Exp9591 Attempt 1. V813 clears the pre-test wall via pre-activation
      checkpoint hygiene and <180s owned tests, reconciles all fourteen V813 outcomes unconditionally, and preserves V789-V812
      lineage with <10 MB hashed sidecars.
    retire_if_same_verdict: true
  - experiment_id: exp9590-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V811, Exp9590 (results/experiment_9590_v811_capstone.json, sha256:983292e69f6df2ad1c631bb98c8cd771d6ff8d7e7e2494cc66601e9a7a8a098b,
      6,968,703 bytes) passed reconciliation_ready_score=1, preserved V789-V810 lineage, enforced <10 MB compact sidecars,
      and declared blocked over upstream V811 gates. Exp9604 unconditionally reconciles all 14 V812 outcomes (exp9591-exp9604),
      preserves V789-V811 lineage byte-for-byte, keeps primary JSON strictly < 10 MB (target < 7 MB) via hashed sidecars,
      and recomputes stable historical FoVer G1-G4 via publication_gate.py.
    retire_if_same_verdict: true
  - experiment_id: exp9576-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V810, exp9576-capstone (sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63, 6,783,601
      bytes) passed reconciliation_ready_score=1 with <10 MB compact sidecars while declaring verdict_class=blocked because
      exp9564 returned union_remediation_ready_score=0. Exp9590 reconciles all 14 V811 outcomes (exp9577-exp9590), preserves
      V789-V810 byte-for-byte, and enforces <10 MB sidecar compactness.
    retire_if_same_verdict: true
  - experiment_id: exp9562-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V809, exp9562-capstone (sha256:55efd197c9398a1f7c064a52d17b646fd38e4469b4488e1ada3326c3546a0f45, 6,699,693
      bytes) passed reconciliation_ready_score=1 with <10 MB compact sidecars while declaring verdict_class=blocked because
      exp9551 returned forward_validation_ready_score=0. Exp9576 reconciles all 14 V810 outcomes (exp9563-exp9576), preserves
      V789-V809 byte-for-byte, and enforces <10 MB sidecar compactness.
    retire_if_same_verdict: true
  - experiment_id: exp9548-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V808, Exp9548 (results/experiment_9548_v808_capstone.json, sha256:008f350863049e6b1fd1f227d87827f4cb71dff482ad2cd175f035401fb4cbd4,
      6,412,788 bytes) passed reconciliation_ready_score=1 and proved compact sidecar offload keeps capstone primary JSON
      well below 10 MB (down from 10.11 MB in V807), reporting verdict_class=blocked solely because Exp9535 disqualified on
      3 Attempt-1 CLI lines and Attempt-2 timeout. Exp9562 reconciles all 14 V809 outcomes (exp9549-exp9562), preserves V789-V808
      byte-for-byte, and enforces <10 MB compact sidecar offload.
    retire_if_same_verdict: true
  - experiment_id: exp9534-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V807, Exp9534 (results/experiment_9534_v807_capstone.json, sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a,
      10,112,203 bytes) reconciled cleanly (reconciliation_ready_score=1) with verdict_class=blocked because Exp9521 disqualified
      solely on direct_consumers_v790 (test_victris_ensemble_selfplay_9286.py:269 still in parallel_coverage) and Exp9522-Exp9523/Exp9525-Exp9533
      stayed blocked. Exp9535 extracts all three legacy Victris files into serial_no_trace (29 shards total), and Exp9548
      additionally offloads bulky historical retirement/outcome tables into hashed sidecars so primary JSON stays well below
      the 10,485,760-byte compact_guard ceiling.
    retire_if_same_verdict: true
  - experiment_id: exp9520-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: In V806, Exp9520 (sha256:8986396a2daf912ba76a0903921647f00d4919210c1ce19cd23ef93a9a684938) passed reconciliation_ready_score=1
      and honestly reported complete_blocked_declared_gate because Exp9507 disqualified on 2 Victris shards under parallel
      coverage contention. Exp9521 fixes that exact contention defect so Exp9534 reconciles the full V807 run.
    retire_if_same_verdict: true
  - experiment_id: exp9506-capstone
    verdict: complete_positive_v805_reconciliation_only
    addressed_by: Exp9506 (results/experiment_9506_v805_capstone.json sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42)
      reconciled V805 (3 executed, 1 pre-gate block, 10 scheduler skips) cleanly; Exp9520 reconciles V806 (exp9507-exp9520)
      including V805 historical lineage and stable G1-G4 publication gates.
    retire_if_same_verdict: true
  - experiment_id: exp9492-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V804, exp9492-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_804.json
      sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap. V805 preserves V804
      byte-for-byte (queue sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e, design sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c),
      flags the operator pre-test checkpoint prerequisite before activation, isolates V793-V804 with read-only root memoization
      in Exp9493, and integrates V805 arXiv/conference findings (2603.02196 Conformal Policy Control ICML 2026 Spotlight reference-policy
      likelihood-ratio guard, 2601.17131 gadget-game sequential-equilibrium subgame refinement, 2605.27482 E2-LoRA ICML 2026
      principal-energy continual drift diagnostic, 2606.01019 Hybrid Verified Decoding payoff-guided verification allocation,
      2609.23742 constrained-decoding semantic gap exact pin, 2606.12478 Boltzmann Attention Ising-coupling lead, 2608.27072
      Fast Weight Attention, VERGE SMT Minimal Correction Subsets, GraphKAN, and ucla-mobility/EnerGS).
    retire_if_same_verdict: true
  - experiment_id: exp9478-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V803, exp9478-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_803.json
      sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9465 could
      launch. V804 preserves V803 byte-for-byte (queue sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646,
      design sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32), flags the operator pre-test checkpoint
      prerequisite before activation, isolates V793-V803 with read-only root memoization in Exp9479, closes the 4 Exp9326
      residuals in Exp9480, and integrates V804 arXiv/conference findings (2611.25981 Safe Subgame Resolving four-term safety
      certificate + blueprint fallback, 2611.31065 Tail-CRC single-pass upper-tail surprise conformal risk control, CompCRC
      additive multi-stage cascade risk budgets, 2509.19830 KAN minimax Sobolev convergence + OpenReview 2026 KAN risk regimes,
      2604.20098 DCF ICML 2026, 2602.01637 CCI TMLR 2026 three-way certification, 2611.02507 Specification-Guided Decoding,
      2512.22597 EnFlow, 2611.14383 Dai & Du EBM perspective, EMNLP 2026 EBT reading difficulty, GPU-CFR, and cpennetier/spectral-graph-diffusion).
    retire_if_same_verdict: true
  - experiment_id: exp9464-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V802, exp9464-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_802.json
      sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9451 could
      launch. V803 preserves V802 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V802 with read-only root memoization in Exp9465, closes the 4 Exp9326 residuals in Exp9466, and integrates V803
      arXiv/conference findings (2602.04364 Anytime-Valid Conformal Risk Control NeurIPS 2026, 2602.16537 Optimal Training-Conditional
      Regret online conformal drift detection, 2508.18473 Multiple-Testing conformal p-value hallucination aggregation ACL
      2026, 2610.06829 CLIFT compositional polarity-aware lift, 2603.28248 Structured Latent-Trajectory EBRM, 2610.41089 CIRCE
      constraint-graph complexity estimation, REDE trajectory denoising, 2609.15439 Online Local Thermodynamic Learning, 2605.24752
      Ising learning-to-sample spectral threshold, 2512.24558 multi-FPGA sparse NQS Boltzmann computers, and 2602.19045 peapods
      / frankenjax / isax / energy-transformer leads).
    retire_if_same_verdict: true
  - experiment_id: exp9450-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V801, exp9450-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_801.json
      sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9437 could
      launch. V802 preserves V801 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V801 with read-only root memoization in Exp9451, closes the 4 Exp9326 residuals in Exp9452, and integrates V802
      arXiv/conference findings (2605.05497 OLCP-Hedge localized online conformal prediction, 2606.06486 RP-Regret adaptive-opponent
      repeated games, 2607.24562 HG-CRC hierarchical group-conditional conformal risk control, 2604.13991 prompt-adaptive
      conformal factuality, 2605.18796 UCCI isotonic cascade routing, 2602.02056 on-chip FPGA spline-locality KAN online learning,
      2602.05595 CAIM controllable analog Ising machine, 2606.11341 Energy-Conserved Neural Pipelines, Extropic Thermo RSI,
      and Logical Intelligence Kona/Aleph).
    retire_if_same_verdict: true
  - experiment_id: exp9436-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V800, exp9436-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_800.json
      sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9423 could
      launch. V801 preserves V800 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V800 with read-only root memoization in Exp9437, closes the 4 Exp9326 residuals in Exp9438, and integrates V801
      arXiv/conference findings (2506.14067 ExAUL adversarial-bandit conformal abstention, 2610.16318 TAPS post-hoc selective
      abstention, 2608.17994 COLM 2026 Clopper-Pearson FDR judging, 2603.04827 Multilevel-KAN spline-to-MLP training, 2603.12248
      EBFT feature-matching EBM, 2407.00740 LaSEr-Edit span localization, 2609.38355 HalluScoring 2026, 2509.23043 IsingFormer
      learned PT proposals, 2604.01564 parallel p-bit Ising cost landscape, Extropic Z1T, uulm-mrm/energy-flow-classifier,
      edisanch/extropic-thrml-exploration).
    retire_if_same_verdict: true
  - experiment_id: exp9422-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V799, exp9422-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_799.json
      sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9409 could
      launch. V800 preserves V799 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V799 with read-only root memoization in Exp9423, closes the 4 Exp9326 residuals in Exp9424, and integrates V800
      arXiv/conference findings (2602.01285 MACI multiplicative conformal inference, EMFuse ICLR 2026 energy-additive policy
      fusion, 2504.15240 Conformalized-KANs, 2610.00985 KAN spline-activation scaling laws, 2609.00581 Enoki, FlowScore, The
      Reasoning Trap, GNNev FM 2026, 2504.09246 Type-Constrained Code Generation, 2503.08918 & 2503.08063 critical Ising samplers,
      ferrotherm Rust Ising, KAMoE JAX).
    retire_if_same_verdict: true
  - experiment_id: exp9408-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V798, exp9408-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_798.json
      sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9395 could
      launch. V799 preserves V798 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V798 with read-only root memoization in Exp9409, closes the 4 Exp9326 residuals in Exp9410, and integrates V799
      arXiv findings (2610.19996 GURI token-identity gray-box detection, 2604.27914 Geometry-Calibrated Conformal Abstention,
      Staggered Integral multi-step conformal horizon guard, LACE capacity trigger, 2610.02066 External Observers, 2509.24770
      CHARM, 2611.00843 Specification-Guided Generation, 2606.25313 1M p-bit multi-FPGA Ising, 2507.02701 T-KAM, 2602.15985
      FPGA-ASIC Ising co-design).
    retire_if_same_verdict: true
  - experiment_id: exp9394-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V797, exp9394-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_797.json
      sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9381 could
      launch. V798 preserves V797 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V797 with read-only root memoization in Exp9395, closes the 4 Exp9326 residuals in Exp9396, and integrates V798
      arXiv findings (2609.07251 Delayed-ACI r=tau/L, Conformalized-KAN, 2607.07026 Diffusion-LM FA constrained decoding,
      2601.07525 In-Writing, 2610.13368 Anechoic FPGA Ising, 2607.00170 Thermodynamic AI, 2610.03972 Ising Machines).
    retire_if_same_verdict: true
  - experiment_id: exp9380-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V796, exp9380-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_796.json
      sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85) because 36 uncommitted/untracked V789-V793
      test files from HEAD ca5b54da3a exceeded the 1200s sequential (-n 0) smart-subset pre-test cap before Exp9367 could
      launch. V797 preserves V796 byte-for-byte, flags the operator pre-test checkpoint prerequisite before activation, isolates
      V793-V796 with read-only root memoization in Exp9381, closes the 4 Exp9326 residuals in Exp9382, and integrates V797
      arXiv findings (2605.18871, 2607.10128, 2510.09312, 2504.05419, 2610.41511, 2503.21076, 2605.14953, 2608.07139).
    retire_if_same_verdict: true
  - experiment_id: exp9366-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V795, exp9366-capstone never executed (experiments_completed=0, results/operational_retro_2026_11_795.json)
      because uncommitted V789-V793 tests (~39 files from HEAD ca5b54da3a) exceeded the 1200s sequential (-n 0) smart-subset
      pre-test cap before Exp9353 could run. V796 preserves V795 byte-for-byte, flags the operator pre-test checkpoint prerequisite
      before activation, isolates V793-V795 with read-only root memoization in Exp9367, closes the 4 Exp9326 residuals in
      Exp9368, and integrates V796 arXiv findings (2611.08977, 2606.10198, 2502.06884, 2503.01195, 2511.08570, 2512.16762).
    retire_if_same_verdict: true
  - experiment_id: exp9352-capstone
    verdict: skipped_pretest_timeout_self_heal_failed
    addressed_by: In V794, exp9352-capstone never executed (experiments_completed=0) because the 39-file uncommitted sequential
      (-n 0) smart-subset pre-test crossed the 1200s conductor timeout after Exp9325 (1070.95s) + Exp9326 added test_v793_validation_remediation_9326.py,
      and generation 793 was not yet isolated in historical_contract_inputs.py. V795 preserves V794 bytes, isolates generation
      793 plus read-only root memoization in Exp9353, closes the 4 Exp9326 residuals in Exp9354, and integrates V795 arXiv
      findings (2605.12306, 2605.20270, 2608.01460, 2609.04445, 2606.19404, 2602.23455).
    retire_if_same_verdict: true
  - experiment_id: exp9338-capstone
    verdict: skipped_pretests_failing
    addressed_by: Exp9338 skipped in V793 on conductor pre-tests after Exp9326 left reporting files mid-state. V794 closes
      all four Exp9326 residuals in Exp9340 and reconciles all 14 V794 outcomes cleanly in Exp9352.
    retire_if_same_verdict: true
  - experiment_id: exp9296-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Exp9296 reconciled V790 outcomes; V791 and V792 truncated before their capstones. Exp9338 unconditionally
      reconciles all 14 NEW V793 outcomes (Exp9325-Exp9338) while preserving V790 Exp9296, V791 Exp9297/9300, and V792 Exp9311/9314
      as immutable facts.
    retire_if_same_verdict: true
  - experiment_id: exp9282-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Unconditional reconciliation of fourteen NEW V790 outcomes (exp9283-exp9296), preserving V789 authenticated
      record (Exp9269 passed contract_ready_score=1, Exp9270 passed 775,834-file lossless corpus walk corpus_scan_ready_score=1,
      Exp9271 ran all 1,226 nodes and exposed five exact shard defects, Exp9272 passed Victris EPO trainer victris_trainer_ready_score=1,
      Exp9282 passed reconciliation_ready_score=1) and V790 new Exp9284 remediation + Exp9286 Victris ensemble self-play RSI.
    retire_if_same_verdict: true
  - experiment_id: exp9268-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 reconciles all fourteen V790 outcomes unconditionally without inventing verdicts
      for absent primaries.
    retire_if_same_verdict: true
  - experiment_id: exp9240-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 keeps missing_file, missing_field and observed zero distinct.
    retire_if_same_verdict: true
  - experiment_id: exp9221-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 preserves retired Exp9181/Exp9182 status and evaluates fresh V790 outcomes
      only.
    retire_if_same_verdict: true
  - experiment_id: exp9207-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 emits stable G1-G4 publication gate status via scripts/publication_gate.py
      --json.
    retire_if_same_verdict: true
  - experiment_id: exp9193-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 separates administrative completeness from scientific outcome and sets current_science_paper_ready=false
      for exposed development.
    retire_if_same_verdict: true
  - experiment_id: exp9179-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 reconciles all fourteen V790 outcomes compactly (<10 MB primary JSON).
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Unconditionally reconcile all fourteen V815 tasks (Exp9633 through Exp9646) and preserve
    the authenticated V790-V792 record: V790 Exp9296 (sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8)
    passed reconciliation_ready_score=1; V791 Exp9297 (sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c)
    blocked on planner mismatch and v788 timeout while Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80)
    passed victris_conformal_belief_ready_score=1; V793 Exp9325 (sha256:73d76058dd920005543c2fa396398a91aeb67733182d2c72aa81a7712a220de9)
    passed all 6 gates across 16/16 shards and Exp9326 fixed 12/13 Exp9271 shards; V794 (preserved queue sha256:4b8475b304c8a92741a2d74d7d42eceb4e0fd85826bd21201c8c7ac8e1074afa,
    preserved design sha256:a5efc135c12e939e8929904a36bb8d66b3c455962f0768ce1e70b70b20574393) completed 0 tasks due to the
    1200s smart-subset pre-test timeout wall (results/operational_retro_2026_11_794.json); V795 (preserved queue sha256:39dfaf31f7daad4013a60846f6c3287995e0148049e523e21fd89b7275515e5d,
    preserved design sha256:54c7d179be6fd9a09be986833fa568c212506628b824d7e8ffd5068eb4715ae2) also completed 0 tasks due to
    the same uncommitted-tree 1200s smart-subset pre-test wall (results/operational_retro_2026_11_795.json sha256:f70fa19dafe878636189dc9035b2bbc04c23115cdfbaf913c7730a4b59d04f21);
    V796 (preserved queue sha256:ae97e021d6d6c90cdfef7a899decbd81da7c0c11ce5e9bf65a8a61b85976d77b, preserved design sha256:a0a28d4b2cc73f311fe2b450700c5105dcdc823d8e86f0940942eed5e7377414)
    also completed 0 tasks due to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_796.json
    sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85); V797 (preserved queue sha256:ae21dd892a7b68178b17f17a6cd192b3fccc31170e58bd2527eee99eee8ff045,
    preserved design sha256:c80a03711e32cd8679033781f7ae263de89a9b6a094cec8dc55943620aae6995) also completed 0 tasks due to
    the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_797.json sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d);
    V798 (preserved queue sha256:0a68b9b59617484affe96f0c0657c131340e7b08389c3549de12e67cf1c95cf4, preserved design sha256:d83550283d326f8c89b457ed48d0e04bd4cfa6fba74423519c7c6e13d400ca41)
    also completed 0 tasks due to the same 36-file uncommitted 1200s smart-subset pre-test wall (results/operational_retro_2026_11_798.json
    sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4); V792 Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee)
    passed replay_authority_ready_score=1 across all 14 consumer shards and blocked solely on V792 4-vs-14 planner truncation
    while Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9) passed victris_td_calibration_ready_score=1
    (max_tick_ms=0.7515, arena_sim_installed=false). Administrative completeness stays separate from scientific benefit; no
    independent generalization is claimed for the exposed human panel.


    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,
    in a prior milestone, or in a reused module.

    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code
    that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there
    is nothing to check, or a check did not run, the gate fails.

    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.
    Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every
    failure and timeout. A health run result never changes a gate, a verdict, or a score.

    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass
    or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process
    safety timeouts and artifact fabrication checks (such as minimum duration) remain.

    4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.

    V814 LINEAGE PRESERVATION & POLICY: Preserve V814 byte-for-byte alongside V789-V813 using openspec/change-proposals/research-roadmap-v814-preserved-20261201.md
    (sha256:c54baba9a279fdb4815bbd0b5f107df250aae6c52c92cf6a7a16608e849dfe55), openspec/change-proposals/research-roadmap-v814-queue-preserved-20261201.yaml
    (sha256:68543abaf1060edff91336bd989d83bf097bfba9a11ea15ad366d5021e8db181), openspec/change-proposals/v814-capstone-inputs.json
    (sha256:3eb1ae976704173b6ca9096dcfa2eaf2f9fd1268cb168fa38720e64f5ab9d236), results/operational_retro_2026_11_814.json
    (sha256:4c3d1ba0b3376db8830f41c55591dff08b4d039e41bd80c190ff0ae1f66f6a8b), results/experiment_9622_v814_victris_coupled_conformal_shield.json
    (sha256:cde98b72c237048704eaaddd666a346640ad863621a5edf1f8c8b21a150b4c62, victris_v15_ready_score=1), and results/experiment_9632_v814_capstone.json
    (sha256:97f2711b1e7db51ed7eacc322f99e4b0a989747e8a8ff7602dde9a9f8065b52c, reconciliation_ready_score=1). Gate reconciliation_ready_score
    strictly on V815 current-milestone checks and direct importers; run older capstone tests in a time-limited non-blocking
    health_run; NEVER assert <180s or any wall-clock test duration in new tests.


    EXISTING CODE TO READ FIRST:

    research-references.md (V815 planning scan); openspec/change-proposals/research-roadmap-v804-queue-preserved-20261126.yaml;
    openspec/change-proposals/research-roadmap-v804-preserved-20261126.md; results/operational_retro_2026_11_804.json; openspec/change-proposals/research-roadmap-v801-queue-preserved-20261125.yaml;
    openspec/change-proposals/research-roadmap-v801-preserved-20261125.md; results/operational_retro_2026_11_801.json; openspec/change-proposals/research-roadmap-v800-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v800-preserved-20261124.md; results/operational_retro_2026_11_800.json; openspec/change-proposals/research-roadmap-v799-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v799-preserved-20261124.md; results/operational_retro_2026_11_799.json; openspec/change-proposals/research-roadmap-v798-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v798-preserved-20261124.md; results/operational_retro_2026_11_798.json; openspec/change-proposals/research-roadmap-v797-queue-preserved-20261124.yaml;
    openspec/change-proposals/research-roadmap-v797-preserved-20261124.md; results/operational_retro_2026_11_797.json; openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml;
    openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v790-preserved-20261121.md;
    openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml; CLAUDE.md; CODEX.md; ops/north-star.md;
    ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/v790_capstone.py; python/carnot/reporting/v790_capstone_evidence.py; scripts/publication_gate.py;
    scripts/recurring_blocker_ledger.py; results/experiment_9325_v793_contract.json; results/experiment_9326_v793_validation_remediation.json;
    results/experiment_9327_forward_qualification.json; results/experiment_9311_v792_contract.json; results/experiment_9314_v792_victris_td_calibration_replay.json;
    results/experiment_9296_v790_capstone.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json;
    openspec/change-proposals/research-roadmap-v795-queue-preserved-20261123.yaml; openspec/change-proposals/research-roadmap-v795-preserved-20261123.md;
    results/operational_retro_2026_11_795.json; openspec/change-proposals/research-roadmap-v796-queue-preserved-20261123.yaml;
    openspec/change-proposals/research-roadmap-v796-preserved-20261123.md; results/operational_retro_2026_11_796.json; research-roadmap.yaml


    V806 AUTHENTICATED LINEAGE TO PRESERVE IN EXP9534: V806 preserved design openspec/change-proposals/research-roadmap-v806-preserved-20261128.md
    (sha256:555943f4feb5eee62ae435a99772f6516190964b45f77202f5826aa34c461b69), V806 preserved queue openspec/change-proposals/research-roadmap-v806-queue-preserved-20261128.yaml
    (sha256:f9ee0158d2aabda7edcd312662290cfc4c5194c271259077d87fbd3587b5a1ac), v806-contract-inputs.json (sha256:b18fa76b1340deca6457e4d37873682590563f52b785a969807aa4bfc6dec736),
    v806-capstone-inputs.json (sha256:1edf1a6b78545a1dc4f9816fc6eaa16ee3c46fe111f07cdd41eadbfabfbc5df7), Exp9507 (sha256:13b38012072031fb08a82b59f27edda10d71773cd3a50767d4dba3edf0af3a86,
    18/20 shards passed, _YAML_CACHE fixed, disqualified solely on 2 Victris shards under parallel coverage contention), Exp9510
    (sha256:20d53555b80619286d2b7de50db12ce006f7d3461195f40442446ef8837e1f4f, victris_v7_ready_score=1, verdict_class=null),
    Exp9520 (sha256:8986396a2daf912ba76a0903921647f00d4919210c1ce19cd23ef93a9a684938, reconciliation_ready_score=1, complete_blocked_declared_gate),
    and results/operational_retro_2026_11_806.json (sha256:c57bae7c64e57ef1b1f138b6444a83d90bdf96f8781db4c8c3797e4baa41f5c4).


    TASK:

    Exp9646: Reconcile fourteen V815 outcomes and exact continuation boundaries. Deliver results/experiment_9646_v815_capstone.json.
    Implement scripts/experiments/experiment_9646_v815_capstone.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate both complete V815 contracts and all fourteen task outcomes in order (exp9633 through exp9646).
    Accept canonical primaries or explicitly identified scheduler skips; absent scientific primaries remain absent. No positive
    upstream gate applies to this unconditional capstone.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9520-V812 and SCENARIO-REPORT-9520-V812, extend specs
    first, and write failing controls before code.

    4. Preserve V789-V792 history explicitly: Exp9270 passed corpus_scan_ready_score=1 across 775,834 files; Exp9271 ran 1,226
    nodes and exposed five mechanical shard defects; Exp9296 passed reconciliation_ready_score=1; Exp9300 passed victris_conformal_belief_ready_score=1;
    V793 Exp9325 (sha256:73d76058dd920005543c2fa396398a91aeb67733182d2c72aa81a7712a220de9) passed all six gates across 16/16
    shards; Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6) passed five_defect_controls=True
    and 12/13 Exp9271 shards before disqualifying on 4 residuals; Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750)
    gate-blocked; Exp9328/Exp9338 skipped on pre-tests; V792 Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9)
    passed victris_td_calibration_ready_score=1 offline.

    5. Account for all fourteen V815 outcomes in exact order: isolated V780-V807 roots and compact 17-shard contract parity
    (Exp9633), four-item residual Exp9326 validation closure (Exp9634), complete 1,226+ node validation union (Exp9635), independent
    Victris depth-limited CFR+ opponent-mixture search (Exp9636), frozen Qwen runtime and three shards (Exp9637-Exp9640),
    exact 900-answer admission (Exp9641), static five-arm energy decisions (Exp9642), six-arm continuous delayed learning
    with E2E-020 recovery plus Exp9225/Exp9244/SCoRE/coverage-collapse shadows (Exp9643), multi-lens decision audit with CRC
    feasibility and SCoRE e-value bounds (Exp9644), and complete service costs with hardware operation limits (Exp9645). Keep
    primary JSON compact (<10 MB) by referencing bulky historical tables via hashed sidecars.

    6. Reduce the two original static bounds, seven original learning bounds, three CES ranking bounds, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error
    branches, and Victris CFR+ opponent-mixture or held-out outcome from independently eligible rows only. Keep missing_file,
    missing_field and observed zero distinct. External absence is terminal blocked, never partial.

    7. Recompute stable historical G1-G4 publication gates using scripts/publication_gate.py --json and report unmet_gates
    separately from current_science_paper_ready=false. Apply repeated-verdict retirement recommendations only to authenticated
    repeated failed scope without editing ops/exclusion_manifest.yaml directly.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue, edit the exclusion manifest, publish externally or push.

    REQUIRED ARTIFACT FIELDS:

    - gate_policy: exact string current_milestone_only_v1; principle: Every artifact reporting a readiness score declares
    its governing gate policy.

    - health_run: object recording older-milestone / repository-wide checks executed after gating checks under a time limit
    (ran, passed, failed, timeouts, wall_time_s, affects_gate=false); principle: Repository health runs are recorded honestly
    and never change a gate, verdict, or score.

    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix
    must agree with its verdict class.

    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence,
    retirement or gate failure is blocked. Only unfinished owned work is partial.

    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every
    blocked result names its failed operand; missing evidence differs from an observed zero.

    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce
    invented measurements.

    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason,
    censor_reason; principle: All comparative headlines must be reproducible from their independent units.

    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings
    and repeated retention do not multiply independent sample size.

    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an
    independent verifier win.

    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and
    fixtures cannot close the independent-verifier gaps.

    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model
    work.

    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal
    before loading; attempted loads remain attempted loads.

    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction
    have different evidence requirements.

    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens;
    principle: Counters must agree with actual operation-specific receipts.

    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.

    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.

    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.

    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original
    authority.

    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.

    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.

    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do
    not establish readiness.

    - required_checks_passed: boolean; principle: Readiness requires every affected check.

    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot
    manufacture success.

    - reconciliation_ready_score: integer 0/1; principle: Administrative completeness stays separate from scientific success.

    - outcome_rows: fourteen ordered task IDs with actual paths, classes and gate operands; principle: No blocked branch disappears
    from the milestone record.

    - publication_gates: historical G1-G4, unmet_gates and current_science_paper_ready=false; principle: Historical paper
    readiness cannot authorize a new exposed-panel claim.


    Preserve V799 zero-execution lineage explicitly: results/operational_retro_2026_11_799.json (sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199,
    experiments_completed=0), preserved queue (sha256:5d90ad881ac3c6c3d31c973430ba46e22c28d5e29b9d4b803c09458b06e09c21), and
    preserved design (sha256:9dff22932cbfdfad7ae62aa099c6e0d6d0e93edba951e18ec4c2cafdcde733dd) with zero fabricated V799 primaries.


    Preserve V800 zero-execution lineage explicitly: results/operational_retro_2026_11_800.json (sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5,
    experiments_completed=0), preserved queue (sha256:df4cd2732664fc48e26cc0f021c435826a27c48f8d1b4becf7a3db86eb9aff58), and
    preserved design (sha256:d3451ff3c02575e062a5f5acb3fa4b25893d273939aa878dbef2b9ac5fb4787b) with zero fabricated V800 primaries.


    Preserve V801 zero-execution lineage explicitly: results/operational_retro_2026_11_801.json (sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889,
    experiments_completed=0), preserved queue (sha256:6f2761346b2ffc8086193a61216eb0a49322ba7a1155ec00b5ef85487ffd6e64), and
    preserved design (sha256:52c7a1ccb2407217ee67188b9175e95f55f6a9a9ce829a9423f7b55314e26a8c) with zero fabricated V801 primaries.


    Preserve V802 zero-execution lineage explicitly: results/operational_retro_2026_11_802.json (sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928,
    experiments_completed=0), preserved queue (sha256:bb11223326c096a272cbdf21d8c0be4bc8133e8c6f815ae5305b2ea4f0bc473e), and
    preserved design (sha256:90a7e18812dd286416543d48a55f3e6704f5a3d133c7b79535b7dbfb60e35b45) with zero fabricated V802 primaries.


    Preserve V803 zero-execution lineage explicitly: results/operational_retro_2026_11_803.json (sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc,
    experiments_completed=0), preserved queue (sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646), and
    preserved design (sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32) with zero fabricated V803 primaries.


    Preserve V804 zero-execution lineage explicitly: results/operational_retro_2026_11_804.json (sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a,
    experiments_completed=0), preserved queue (sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e), and
    preserved design (sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c) with zero fabricated V804 primaries.


    V805 LINEAGE TO PRESERVE EXPLICITLY IN EXP9520:

    Authenticate V805 (2026.11.805) byte-for-byte with 3 executed tasks (Exp9493 disqualified on 8 historical shards from
    _YAML_CACHE +541..+957MB leak and v788_contract_b mutable-cache regression; Exp9496 qualified v6_exp9496 offline with
    victris_cfr_search_ready_score=1; Exp9506 reconciled all 14 outcomes), 1 pre-gate block (Exp9494), and 10 scheduler skips
    (Exp9495, Exp9497-Exp9505):

    - openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml (sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0)

    - openspec/change-proposals/research-roadmap-v805-preserved-20261128.md (sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1)

    - openspec/change-proposals/v805-contract-inputs.json (sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9)

    - openspec/change-proposals/v805-capstone-inputs.json (sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528)

    - results/experiment_9493_v805_contract.json (sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab)

    - results/experiment_9494_validation_closure.json (sha256:2a1b449870c2fae22ce0ed8cd03d43a0be1302b3a4cd522b696ae4a8e199a761)

    - results/experiment_9496_v805_victris_cfr_opponent_search.json (sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e)

    - results/experiment_9506_v805_capstone.json (sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42)

    - results/operational_retro_2026_11_805.json (sha256:9a3ba5f0550e805ce007e0f5237c0c56850693444a283142963f9e9b5531a144)

    Never declare verdict_class=''partial'' when incompleteness is external/upstream — emit ''blocked'' if upstream gates
    blocked the run or ''positive'' strictly for administrative reconciliation with current_science_paper_ready=false when
    science branches stayed blocked. Emit flushed progress lines and write any file over 200 lines in <=200-line chunks.


    V807 preserved authority to include verbatim in openspec/change-proposals/v809-capstone-inputs.json and reconciliation:

    - openspec/change-proposals/research-roadmap-v807-preserved-20261128.md (sha256:42c54d7f274d3128a380635d3c44247628267845f33c6d7a89b3656b5bb605c9)

    - openspec/change-proposals/research-roadmap-v807-queue-preserved-20261128.yaml (sha256:6dbce6f97477e7b66470aa8c753b690b39bc8e7727046d52a3c0c8205fc15b5d)

    - openspec/change-proposals/v807-contract-inputs.json (sha256:c4680bac9e86cb61fd5321ff87ecb4b8e52fe72962a2ce539a24d3799a1ef923)

    - openspec/change-proposals/v807-capstone-inputs.json (sha256:cc24afeaf85509818d8303aa59873de9daa0edd12e547a4c88855327fde7cb8d)

    - results/experiment_9521_v807_contract.json (sha256:d13cd7dc2c3c6c68c51319e29a27cb03f0452eacb761a7dbc5b2867845a44431)

    - results/experiment_9522_validation_closure.json (sha256:99dd6baadb88ec7d035e34b3cb79ff485ec862c0294268be4db4b616dbf6207e)

    - results/experiment_9524_v807_victris_depth_limited_counter.json (sha256:d7fd8c95800f86f55fd01d47b1a423f922beb5ee1c225f3ef4e12afaccdc975d)

    - results/experiment_9534_v807_capstone.json (sha256:661fecbc14f388b24187aa4474b00b17d4f4c10d0b74c090ee88f8b1e1202d3a)

    - results/operational_retro_2026_11_807.json (sha256:fa421b7c8d1c82bf5b95d67621f12f4327d9157a75a2e2ef7940d4667c3bb5bb)


    CRITICAL V812 PRIMARY-SIZE COMPACTNESS REQUIREMENT (< 10 MB):

    results/experiment_9534_v807_capstone.json reached 10,112,203 bytes (only 373 KB below MAX_PRIMARY_BYTES = 10,485,760)
    because preserved_v805_retirement (821 KB), preserved_v806_retirement (853 KB), and retirement_recommendations (882 KB)
    were embedded inline. In python/carnot/reporting/v815_capstone.py, write bulky preserved historical retirement and outcome
    tables (including preserved_v805_retirement, preserved_v806_retirement, preserved_v807_retirement, and detailed retirement_recommendations)
    to hashed compact sidecar JSON files listed in compact_table_references (keeping exact SHA-256 digests, counts, and summary
    verdicts inline in the primary JSON) so results/experiment_9646_v815_capstone.json stays strictly below 10,485,760 bytes
    (target < 7 MB) with zero loss of auditability.



    V808 preserved authority to include verbatim in openspec/change-proposals/v809-capstone-inputs.json and reconciliation:

    - openspec/change-proposals/research-roadmap-v808-preserved-20261129.md (sha256:6d008777752dce0233542b6e46ec1a2e87c05e964aa207cb9aaa91a9e99270f4)

    - openspec/change-proposals/research-roadmap-v808-queue-preserved-20261129.yaml (sha256:69697164402553b57cc2e346539411855139450f2fd90b5d0872adcc651652c8)

    - openspec/change-proposals/v808-contract-inputs.json (sha256:cf6e082dcfe2cb09244d88543f47dec9b1757c3f60f4ae92f2e52567ab7c2451)

    - openspec/change-proposals/v808-capstone-inputs.json (sha256:4d35a03f91adf75fd01f00f344cfe3fbbcaef69eee9bc480ea0909a3c993cd0e)

    - results/experiment_9535_v808_contract.json (sha256:f08126f1b6b0f7b00036537fa33a5373d955b9c22d0f0bf07cdd91dc97584994)

    - results/experiment_9536_validation_closure.json (sha256:70e72fa2af38bf6dc93cd81016d2b74d3f8b46139ab069dec9e4bc607c1690af)

    - results/experiment_9538_v808_victris_imperfect_recall_rm.json (sha256:8367b64122ce7f7e213a9334f35aae58545e6aebc89a3953c64f2e1be943f974)

    - results/experiment_9548_v808_capstone.json (sha256:008f350863049e6b1fd1f227d87827f4cb71dff482ad2cd175f035401fb4cbd4)

    - results/operational_retro_2026_11_808.json (sha256:de80a7e2af1bc842a5833db2c45b8696336c0fafdbd330383ce379dad90bf6eb)

    Also keep preserved_v808_retirement and all bulky historical retirement/outcome tables in hashed compact sidecars listed
    in compact_table_references so results/experiment_9646_v815_capstone.json stays strictly below 10,485,760 bytes (target
    < 7 MB) with zero loss of auditability.



    V809 AUTHENTICATED LINEAGE TO PRESERVE BYTE-FOR-BYTE IN EXP9590:

    - openspec/change-proposals/research-roadmap-v809-preserved-20261129.md (sha256:3e465c21320495432b8109571fc9d80ed810d2b38feb2465a7bf0a5748bc0726)

    - openspec/change-proposals/research-roadmap-v809-queue-preserved-20261129.yaml (sha256:117fbae08c664c9eafeac7102aa4821a2dd119ad5a7e207f44c191102ca01af7)

    - openspec/change-proposals/v809-contract-inputs.json (sha256:4659aa7d479f2b9cb68e7e6063826e0bf1f4cddc9646e9986223890d9568d783)

    - openspec/change-proposals/v809-capstone-inputs.json (sha256:191bafb620f92d8b53c9705e078bd1132c697d8a0c7d315e4666bfc60bfcfe27)

    - results/experiment_9549_v809_contract.json (sha256:0c07a265128bc776feab0d2bcd46d6fc2d322de1e6212112fa2a5c611ef13ad5,
    complete_positive_v809_contract, 33/33 shards passed)

    - results/experiment_9550_v809_validation_closure.json (sha256:8d57bc4fc7b4ca4740a5cfdd7f5506423610ee5b79804083eea4965dfded2983,
    shard_remediation_ready_score=1, all 4 Exp9326 residuals closed)

    - results/experiment_9551_v809_forward_qualification.json (sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43,
    forward_validation_ready_score=0, 1420/1705 nodes, surfaced 4 mechanical defects closed by Exp9634)

    - results/experiment_9552_v809_victris_alternating_prm.json (sha256:77f04c49b24149b47bf50120596731abd8c982454295ea549f520becc64ec00b,
    victris_v10_ready_score=1, verdict_class=null)

    - results/experiment_9562_v809_capstone.json (sha256:55efd197c9398a1f7c064a52d17b646fd38e4469b4488e1ada3326c3546a0f45,
    reconciliation_ready_score=1, 6,699,693 bytes)

    - results/operational_retro_2026_11_809.json (sha256:654a3fc2b3cfd1bbbadd8a98655ce7365a587c881cb362c53c593b41d7f49592)

    Keep preserved_v809_retirement and all bulky historical tables in hashed compact sidecars listed in compact_table_references
    so results/experiment_9646_v815_capstone.json stays strictly below 10,485,760 bytes (target < 7 MB).



    V810 AUTHENTICATED LINEAGE TO PRESERVE IN EXP9590:

    - openspec/change-proposals/research-roadmap-v810-preserved-20261129.md (sha256:2d1cfe7d2d9e39c39639234a87467e78fa68e031acbf8de1e28a43625f084f6e)

    - openspec/change-proposals/research-roadmap-v810-queue-preserved-20261129.yaml (sha256:708a4a32723ddbf3931805a66c35478f6480efc5ed01a1c5cc6cb3be2c1c6e71)

    - openspec/change-proposals/v810-contract-inputs.json (sha256:c6a7bb3d91850d47a920da19654fd1b979bb34931618eebeffc750b6410dfd1d)

    - openspec/change-proposals/v810-capstone-inputs.json (sha256:40858c2c93bc3e5142464bd863ebcd036f5dfc0709c8df6c3cf8610588e68042)

    - results/experiment_9563_v810_contract.json (sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42,
    contract_ready_score=1, 37/37 shards passed)

    - results/experiment_9564_v810_union_remediation.json (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4,
    union_remediation_ready_score=0, shard_target_corpus 587.24s, three exact scheduling/budget residuals)

    - results/experiment_9565_forward_qualification.json (sha256:5bae8239e18495bcb999727d77e5805c2451ae70f558f0ac3e84c00f626adc0a,
    blocked_gate_check_failed)

    - results/experiment_9566_v810_victris_constrained_rm.json (sha256:e512c262a19538c71a8213ea2157d6acc03bce4b8e2ade179a8633f09b3500d7,
    victris_v11_ready_score=1, verdict_class=null)

    - results/experiment_9576_v810_capstone.json (sha256:33d0755394001b832d0fa99872b9b008e092de318d47aeb37d929d443434ac63,
    reconciliation_ready_score=1, verdict_class=blocked)

    - results/operational_retro_2026_11_810.json (sha256:2bb9ec820898df699b5c192ae33ff5640c15e7d09353da17fb1fbb650632d3e4)

    Keep preserved_v810_retirement and all bulky historical tables in hashed compact sidecars listed in compact_table_references
    so results/experiment_9646_v815_capstone.json stays strictly below 10,485,760 bytes (target < 7 MB).



    V811 AUTHENTICATED LINEAGE TO PRESERVE IN EXP9604:

    - openspec/change-proposals/research-roadmap-v811-preserved-20261130.md (sha256:d3862a0dff8fedfd360786345249bf9e53656d61baa59ef4d10ac97f67cb012c)

    - openspec/change-proposals/research-roadmap-v811-queue-preserved-20261130.yaml (sha256:3a6919d641c7543352cd0c746511d9c31145010873db4bd7b4b8e61c776449ef)

    - openspec/change-proposals/v811-contract-inputs.json (sha256:8f90f3e54b69d4470a4893af37e124862e93c7d3f71a2b590f0354dca26d0c4f)

    - openspec/change-proposals/v811-capstone-inputs.json (sha256:d113ced66bb81f0947e8ddf121d4ea47c0748d29b963ab38de384565fc6cce81)

    - results/experiment_9577_v811_contract.json (sha256:c959932bdaa7ad8db71f9339327ab3f0b92231645c61b7b762c172c4d10a5486,
    contract_ready_score=0, 30/30 parallel reporting shards passed; owned_tests 1800s timeout and 4800s deadline exhaustion
    closed by Exp9633)

    - results/experiment_9578_union_remediation.json (sha256:44f81ada5826e8eb3640da3a6504e07afaa07671c06697b5413c49bc10b244db,
    blocked_gate_check_failed)

    - results/experiment_9580_v811_victris_optimal_alt_regret.json (sha256:2c0a5a958c1bca352214ffb1b2d7da1b6a2df33e32cce77884968dec86600d0e,
    victris_v12_ready_score=0, 6/6 algorithm checks and 100% coverage passed; direct_consumers COVERAGE_* env leak closed
    by Exp9636)

    - results/experiment_9590_v811_capstone.json (sha256:983292e69f6df2ad1c631bb98c8cd771d6ff8d7e7e2494cc66601e9a7a8a098b,
    reconciliation_ready_score=1, verdict_class=blocked)

    - results/operational_retro_2026_11_811.json (sha256:7539456ae4e9325260d3340d51157d18b880124deb87b9a852cda394cb6393a3)

    Keep preserved_v811_retirement and all bulky historical tables in hashed compact sidecars listed in compact_table_references
    so results/experiment_9646_v815_capstone.json stays strictly below 10,485,760 bytes (target < 7 MB).


    V812 LINEAGE PRESERVATION & FAST UNIT TESTS: Authenticate preserved V812 records byte-for-byte (openspec/change-proposals/research-roadmap-v812-preserved-20261130.md
    sha256:69ac2669d25c4702480542b6993acd488fc4fe4fb774f560ad21701ff4ba9aa7, openspec/change-proposals/research-roadmap-v812-queue-preserved-20261130.yaml
    sha256:e1cb6dec134aef2916d71d51e7bc927efd946d3a50311e417ff78afe6d65c11c, openspec/change-proposals/v812-contract-inputs.json
    sha256:7cc9d612c97d33971feef4a5e622c708b8e435f05cc846003cd20f9656cd6a7b, and results/operational_retro_2026_11_812.json
    sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53 recording experiments_completed=0). Keep tests/python/test_v815_capstone_9646.py
    with 100.0 percent (reporting test duration only, zero wall-clock assertions) and owned coverage and offload bulky tables
    to hashed compact sidecars so primary JSON stays strictly <10 MB (target <7 MB).


    V813 ZERO-EXECUTION LINEAGE PRESERVATION & FAST UNIT TESTS: Authenticate preserved V813 records byte-for-byte (openspec/change-proposals/research-roadmap-v813-preserved-20261130.md
    sha256:a8e78f546cbc29ade74e4eda516ea7b758148a75a17ccf8bfc47f6ef6ee6859e, openspec/change-proposals/research-roadmap-v813-queue-preserved-20261130.yaml
    sha256:008d1b9ee8816440ad44d27eb1786a13ef725e2b0b7822e07b9a1a76802562ed, and results/operational_retro_2026_11_813.json
    sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb recording experiments_completed=0 and timing_integrity_mismatch=true
    with zero V813 primaries). Keep tests/python/test_v815_capstone_9646.py with 100.0 percent (reporting test duration only,
    zero wall-clock assertions) and owned coverage and offload bulky tables to hashed compact sidecars so results/experiment_9646_v815_capstone.json
    stays strictly <10 MB (target <7 MB).


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9646_v815_capstone.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
```
