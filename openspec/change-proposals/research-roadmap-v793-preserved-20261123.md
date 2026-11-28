# Carnot Research Roadmap v793: Isolate V792 Replay Root, Five-Defect Validation Remediation, Victris Depth-Limited CFR Opponent-Mixture Search, and Human Energy Decisions

**Milestone:** 2026.11.793
**Created:** 2026-11-22 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.11.792, scheduling complete.
**Execution contract:** Exactly **14 tasks, Exp9325 through Exp9338**, in the
order below, across **four phases**. The full embedded YAML contract below must
equal `research-roadmap-next.yaml`, including prompts, gates, and model metadata.

The [V792 preserved queue](research-roadmap-v792-queue-preserved-20261122.yaml)
(`sha256:a4571bd4679c5e0b8bcdde184900f9749acaa961c69a808ae4670a9e8e06f468`) is saved byte for byte alongside the
[V790 preserved design](research-roadmap-v790-preserved-20261121.md)
(`sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177`) that V791 and V792 ran against, and the
[V791 preserved queue](research-roadmap-v791-queue-preserved-20261122.yaml)
(`sha256:c66d6fc81c758107f9042526ea6c5f1ec00945de083eaa78684b330d221724aa`). The active queue (`research-roadmap.yaml`), conductor,
completion archive, and exclusion manifest remain unchanged.

## What V792 proved

| Experiment | Observed outcome | What it does not establish |
|---|---|---|
| Exp9311 | `complete_blocked_v792_contract` (`sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee`, `7.57 MB`). **PASSED** `replay_authority_ready_score=1` across all 14 consumer shards (`core` 211s, `v782` 470s, `v783` 448s, `v784` 704s, `v785` 363s, `v786` 248s, `v787` 628s, `v788_contract_a` 406s, `v788_contract_b` 1014s, `v788_capstone` 341s, `v789` 464s, `v790` 572s, `v791_contract` 505s, `v791_victris` 143s), `source_ready_score=1`, `static_methods_ready_score=1`, `online_methods_ready_score=1`, and `required_checks_passed=true` | Blocked solely on `contract_ready_score=0` because V792 shipped only 4 YAML tasks (`exp9311`–`exp9314`) against a stale V790 `research-roadmap-vNEXT.md`; `v788_contract_b` ran 1013.8s against a 1200s ceiling |
| Exp9312–Exp9313 | `Exp9312` (`sha256:c7819ea84a48e67a38576eadeda00f89a37fa29c1329927c44f68c195ffe3057`) skipped (`blocked_gate_check_failed` on `exp9311-contract.contract_ready_score==1`); `Exp9313` skipped (`blocked_upstream_retired`) | The five measured `Exp9271` validation shard defects and full 1,226+ node union remain ready to execute once contract parity passes |
| Exp9314 | `complete_null_victris_td_calibration_qualified_no_arena_sim` (`sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9`, `103 KB`). **PASSED** `victris_td_calibration_ready_score=1`, `required_checks_passed=true`, 100% owned coverage, cyclic-GC-guarded sub-5ms timing (`max_tick_ms=0.7515`), TD($\lambda$) Brier reduction (`0.1503 -> 0.0085` at `H=3`), continual-calibration replay retention (`0.7778` vs `0.1111`), corrupted-feedback OCP stability, and deterministic replay/Bradley-Terry audit | `arena_sim_installed=false`, `heldout_matches_played=0`, `scientific_effect_measured=false`; real simulator win rates remain unmeasured until the `arena-sim` wheel is installed |

**Two tasks ran and two skipped.** Authority is
`results/experiment_9311_v792_contract.json`,
`results/experiment_9312_validation_remediation.json`,
`results/experiment_9314_v792_victris_td_calibration_replay.json`,
and `ops/conductor-log.md`.

Three concrete changes govern V793:

1. **Close the V791/V792 planner contract mismatch mechanically (`Exp9325`).**
   V792 already eliminated the V790/V791 1200s consumer timeout
   (`replay_authority_ready_score=1`, 14/14 shards green). V793 generates both
   `research-roadmap-next.yaml` and `openspec/change-proposals/research-roadmap-vNEXT.md`
   from one programmatic builder with exact 14-for-14 object, table, and
   literal-brace parity (`exp9325`–`exp9338`), raises `direct_consumers_v788_contract_b`
   from 1200s to 1800s for headroom, isolates generation 792, and adds
   `direct_consumers_v792_contract` (1800s) and `direct_consumers_v792_victris`
   (1200s) for 16 bounded shards total.
2. **Advance Victris Arena RSI from TD-calibrated greedy selection to depth-limited CFR+ subgame search and online non-stationary opponent-mixture adaptation (`Exp9328`).**
   Building on `Exp9258`, `Exp9272`, `Exp9286`, `Exp9300`, and `Exp9314`,
   `Exp9328` uses the ungated Phase 1 CPU slot to implement
   `python/carnot/victris/subgame_cfr.py` (`arXiv:2605.19928`, `2605.14277`)
   and `python/carnot/victris/opponent_mixture.py` (`arXiv:2602.07205`),
   keeping strict cyclic-GC-guarded `<5 ms/tick` CPU latency, zero LLM calls,
   zero opponent-shout leakage, standalone bundle round-trip parity, and a
   6-generation Bradley-Terry audit (`v1_exp9258`–`v6_exp9328`).
3. **Execute five-defect remediation, complete validation, frozen Qwen3.8-27B human-panel logits, calibrated static/online learning, and V793 conformal/hardware diagnostics (`Exp9326`–`Exp9327`, `Exp9329`–`Exp9338`).**
   Once `Exp9325` passes both contract and replay gates, `Exp9326` fixes all
   five measured `Exp9271` shard defects, `Exp9327` runs the 1,226+ node union,
   `Exp9329`–`Exp9333` collect all 900 answers with frozen
   `unsloth/Qwen3.8-27B-GGUF`, `Exp9334`–`Exp9336` run the frozen five-arm
   static and six-arm continuous delayed learners plus V793 descriptive CRC
   feasibility (`arXiv:2606.29054`) and SCoRE e-value selective-risk
   (`arXiv:2603.24704`) diagnostics, and `Exp9337`–`Exp9338` measure complete
   service costs, hardware leads, and 14-outcome reconciliation.

## Three biggest gaps between current state and PRD

1. **FR-12: an oracle-distinct factual verifier.** Authenticated human labels
   (`Exp9097`), frozen static/online methods (`Exp9126`, `Exp9132`), lossless
   corpus scanning (`Exp9270`), replay authority (`Exp9311`), and descriptive
   ambiguity/deferral/conformal protocols (`Exp9211`, `Exp9225`, `Exp9244`) are
   qualified. Only the five mechanical shard defects surfaced by `Exp9271` stand
   between Carnot and the matched frozen `unsloth/Qwen3.8-27B-GGUF`
   energy-versus-probability benchmark (`Exp9325`–`Exp9327`, `Exp9329`–`Exp9336`).
2. **FR-06/FR-11: autonomous continuous self-learning.** Durable recovery and
   the Victris TD($\lambda$) calibrated critic exist, but real online
   future-loss gain on human errors and strategic multi-agent opponent
   adaptation remain open. V793 advances both: `Exp9328` builds online
   non-stationary opponent-mixture adaptation and depth-limited CFR+ search on
   top of the `Exp9314` TD($\lambda$) critic, while `Exp9335` executes the
   frozen six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit
   recovery and non-interfering shadow telemetry.
3. **FR-05/FR-08/NFR-01: reproducible, affordable whole-service execution.**
   Compact sidecars, lossless corpus scanning (`Exp9270`), and 14/14 consumer
   replay shards (`Exp9311`) are proven. V793 finishes the single-pass 1,226+
   node validation union (`Exp9326`–`Exp9327`) and measures complete cold/warm
   raw-text forward and durable adaptation costs mapped to actual supported
   hardware operations (`Exp9337`).

The November 7 north star remains the oracle-distinct verifier. ARC stays
opportunistic and is not scheduled in V793. Generator weights stay frozen.

## Research recorded before experiment design

The V793 scan in [research-references.md](../../research-references.md) checks
all eight primary arXiv topics and all six secondary channels on 2026-11-22 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| [Real-Time Parallel CFR, 2605.19928](https://arxiv.org/abs/2605.19928); [Parallelizing CFR, 2605.14277](https://arxiv.org/abs/2605.14277); [Uninformed Markov Games, 2602.07205](https://arxiv.org/abs/2602.07205) | Depth-limited CFR+ subgame solver (`subgame_cfr.py`) backed by `Exp9314` TD($\lambda$) horizon critic and online non-stationary opponent-mixture adapter (`opponent_mixture.py`) in `Exp9328` | Offline only; `<5 ms/tick`, zero LLM calls, zero live-ladder access, never fabricates `arena_sim` matches when wheel is absent |
| [When Can CRC Certify LLM Outputs?, 2606.29054](https://arxiv.org/abs/2606.29054); [SCoRE Conformal Selective Prediction, 2603.24704](https://arxiv.org/abs/2603.24704) | Non-interfering SCoRE e-value selective-risk shadow in `Exp9335`; closed-form CRC pre-deployment feasibility and SCoRE selective-risk audit slices in `Exp9336` | Shadow and descriptive only; never alters frozen `Exp9126`/`Exp9132` primary bounds or `CAL50` promotion guard |
| [SparseKAN, 2608.00859](https://arxiv.org/abs/2608.00859); [Concurrent FPGA KAN, 2512.18921](https://arxiv.org/abs/2512.18921); [Programmable k-local Ising & Optical KANs, 2508.17440](https://arxiv.org/abs/2508.17440); `AndresCdo/kan-rust`; `FhG-IISB/foundax`; `Magic-Man-us/RustPhysicsEngine` | External hardware and Rust/JAX verification leads logged honestly in `Exp9337` | Future operation-mapping leads only; never local FPGA/TSU timing or speedup claims |
| [EBM-CoT, 2511.07124](https://arxiv.org/abs/2511.07124); [DiffuTruth, 2602.11364](https://arxiv.org/abs/2602.11364); [Draft-Conditioned Constrained Decoding, 2603.03305](https://arxiv.org/abs/2603.03305) | Recorded in `research-references.md` for post-panel verifier and guided-decoding phases | Deferred; do not modify frozen `Exp9126` features or update `Qwen3.8-27B` weights |

Secondary channel notes: checked OpenReview / Hugging Face Papers (*EVIDICT*,
*Spilled Energy* `2602.18671`, *EBT* `2507.02092`), Semantic Scholar citation
trails for `2507.02092` and `2512.15605` (retaining prior verified counts
without inventing totals), GitHub (`FhG-IISB/foundax`, `AndresCdo/kan-rust`,
`srigas/jaxKAN`, `extropic-ai/torx`, `Magic-Man-us/RustPhysicsEngine`,
`iitis/StatisticalVerificationOfIsingEnergies`), Extropic (`extropic.ai/writing`),
and Logical Intelligence Kona 1.0. External vendor claims stay leads only.

## Architecture

```mermaid
flowchart TD
  O["Authenticated Exp9097 and qualified Exp9126/9132/9211/9225/9244/9258/9270/9272/9286/9300/9314 authorities"]
  R["Sixteen bounded consumer shards and isolated V780-V792 roots"]
  C["Exp9325: Exact 14-task V793 parity, 16 consumer shards, and isolated V792 root"]
  F["Exp9326: Remediate all 5 measured Exp9271 shard defects and verify 13 shards"]
  V["Exp9327: Complete 1,226+ node V793 validation union"]
  U["Exp9328: Independent Victris depth-limited CFR+ search and opponent-mixture adapter"]
  Q["Exp9329: Frozen Qwen3.8-27B forward qualification"]
  A["Exp9330: Shard A (qids 0:100)"]
  B["Exp9331: Shard B (qids 100:200)"]
  D["Exp9332: Shard C (qids 200:300)"]
  J["Exp9333: Exact 900-answer cohort admission"]
  S["Exp9334: Five static calibrated binary-energy decision arms"]
  L["Exp9335: Six delayed-learning arms, E2E-020 recovery, deferral/CA-OCRC/SCoRE/shift shadows"]
  E["Exp9336: Multi-lens audit + CRC feasibility + SCoRE e-values + rare-error floor"]
  K["Exp9337: Complete raw-text and durable adaptation service costs"]
  Z["Exp9338: Unconditional 14-outcome capstone reconciliation"]
  R --> C --> F --> V --> Q
  O --> C
  O -. "qualified Exp9270 lossless prefilter" .-> F
  O -. "qualified Exp9258-Exp9314 Victris stack" .-> U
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

## Phase 1 — Isolated V792 Root, Five-Defect Validation Remediation, Full Validation Union, and Victris Depth-Limited CFR+ Opponent Search (Exp9325–Exp9328)

`Exp9325` adds generation 792 to `historical_contract_inputs.py` using the
preserved V792 queue (`sha256:a4571bd4679c5e0b8bcdde184900f9749acaa961c69a808ae4670a9e8e06f468`) and V790 design (`sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177`), keeps
`direct_consumers_v788_contract` split into `part_a` (1200s) and `part_b`
(raised to 1800s after 1013.8s measured in `Exp9311`), adds
`direct_consumers_v792_contract` (1800s) and `direct_consumers_v792_victris`
(1200s) for 16 bounded shards total, preserves `<10 MB` compact sidecars, and
authenticates all 14 matching V793 tasks (`exp9325`–`exp9338`).

`Exp9326` fixes all five exact mechanical defects surfaced by `Exp9271` without
weakening any assertion and verifies all 13 previously-failing shards pass
individually while preserving `Exp9270`'s lossless corpus prefilter.

`Exp9327` executes the complete remediated 1,226+ node validation union once
across parallel disjoint whole-module shards with compact hashed sidecars,
achieving `forward_validation_ready_score=1`.

`Exp9328` has no upstream gate. It advances the `Victris Arena Self-Improvement
Floor`, `Energy-Based Calibrated-Decision Training Floor`, and FR-11 continuous
self-learning by building `python/carnot/victris/subgame_cfr.py` (depth-limited
CFR+ backed by the `Exp9314` TD($\lambda$) horizon-energy critic) and
`python/carnot/victris/opponent_mixture.py` (online non-stationary
opponent-mixture adapter with replay calibration guard, `<5 ms/tick` GC-guarded
bundle, and 6-generation Bradley-Terry audit). If `arena_sim` is absent, it
qualifies cleanly offline (`verdict_class=null`, `heldout_matches_played=0`,
zero fabricated matches).

## Phase 2 — Collect Frozen Qwen3.8-27B Logits for the Unchanged Human Panel (Exp9329–Exp9333)

`Exp9329` qualifies serial versus `chunk128` teacher-forced forwards for frozen
`unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) on GPU0 and projects all three 300-answer
shard budgets. `Exp9330`–`Exp9332` share one collector module with per-qid
checkpoints across disjoint lexical ranges (`0:100`, `100:200`, `200:300`) and
hashed sidecars. `Exp9333` admits exactly the original 900 answers and 300 qids,
cold-recomputes designated raw-vector statistics, and emits separate static
(`TRAIN150`) and online (`TRAIN100`) views plus token-entropy sequences for CES.

## Phase 3 — Static Energy Decisions, Continuous Self-Learning, and Multi-Lens Audit (Exp9334–Exp9336)

`Exp9334` fulfills the `Energy-Based Calibrated-Decision Training Floor` by
fitting the five fixed binary Gibbs energy arms (`Exp9126`) on `TRAIN150`,
calibrating temperature on `CAL50`, and sealing all `TEST100` typed decisions
before evaluator access. `Exp9335` executes the continuous self-learning (FR-11)
six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit recovery plus
non-interfering `Exp9225`, `Exp9244`, `arXiv:2610.10829`, `arXiv:2611.23427`,
`arXiv:2603.24704` (SCoRE e-value selective risk), and `arXiv:2604.23987` /
`2605.20515` (coverage-collapse and corrupted-feedback) shadow streams.
`Exp9336` audits every eligible static and learning branch independently against
all frozen primary and secondary bounds plus descriptive `arXiv:2606.29054` CRC
feasibility phase diagrams and `arXiv:2603.24704` SCoRE e-value selective-risk
bounds.

## Phase 4 — Complete Service Costs, Hardware Operation Limits, and Reconciliation (Exp9337–Exp9338)

`Exp9337` times every eligible raw-text forward and durable continuous-learning
service end-to-end across three fresh processes and maps measured component
fractions to actual supported hardware operations (Amdahl ceilings, local board
limits, and V789–V793 KAN/Ising/FPGA/TSU literature leads). `Exp9338`
unconditionally reconciles all 14 V793 outcomes, recomputes stable historical
G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V792 history, and
freezes exact continuation boundaries.

## Inherited methods and acceptance thresholds

V793 preserves all immutable scientific methods, arms, cohorts, and acceptance
thresholds from `Exp9126`, `Exp9132`, `Exp9211`, `Exp9225`, `Exp9244`,
`Exp9258`, `Exp9270`, `Exp9272`, `Exp9286`, `Exp9300`, and `Exp9314` without
weakening any bound:

- **Lossless corpus walk (`Exp9270`):** Preserve the qualified five-sentinel
  streaming reader across all recursive `results/**/*.json` files.
- **Whole-answer forward statistics (`Exp9329`–`Exp9333`):** Frozen
  `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) via embedded `llama.cpp` tokenizer
  (no BOS, no chat template), literal `Question:\n` / `\nAnswer:\n` prefix,
  right caps 256/768, `chunk128`, float64 `L_i`, `NLL_i`, `H_i`, `M_i=-L_i`,
  `D_i=-z_i[a_i]+L_(i+1)`. Retain designated full-vocabulary vectors for global
  first 20 lexical qids / all siblings / first 8 positions.
- **Static binary Gibbs energy (`Exp9334`):** Five arms (`prevalence`,
  `probability_length`, `raw_energy`, `combined`, `combined_donor`), `TRAIN150`
  imputation/scaling, ridge `0.01`, L-BFGS-B zero start (`gtol=1e-7`,
  `ftol=1e-12`, grad inf-norm `<= 1e-6`), `CAL50` temperature in `[0.5, 1, 2, 4]`,
  accept `<= 0.1`, reject `>= 0.9`, else escalate. `energy_increment_score=1`
  requires both combined Brier improvement lower bounds `> 0` vs
  `probability_length` and `donor` (10000 paired `TEST100`-qid draws, seed
  `777121`, one-sided tail `0.05/2`), defined accepted risk, and no
  accepted-risk increase vs `probability_length`.
- **Continuous delayed self-learning (`Exp9335`):** `SHA256('v776-online'+qid)`
  split (`TRAIN100` init, ten 5-qid streams, `CAL50` guard, `TEST100` retention),
  fixed 57-column cubic B-spline basis (`knots=[-1,-1,-1,-1,-0.5,0,0.5,1,1,1,1]`),
  six primary arms, AdaGrad `lr=0.05`, L2 clip `1.0`, anchor `0.01`, `CAL50`
  promotion guard (Brier increase `<= 0.005`, error increase `<= 0`), atomic
  snapshots with genuine E2E-020 hard-exit recovery. `learning_signal_score=1`
  requires all five adaptive-spline future Brier lower bounds `> 0`, retained
  Brier upper `<= 0.005`, retained error upper `<= 0` (10000 paired stream
  draws, seed `778135`, tail `0.05/7`), and exact hard-exit recovery.
- **Descriptive and secondary audits (`Exp9336`):** Exact population Brier
  moments within `1e-12`, gauge shifts (`c_i=3` and `c_i=3*(-1)^i`), secondary
  CES entropy reference (`seed=782190`, tail `0.05/3`), qualified `Exp9211` /
  `Exp9225` / `Exp9244` reducers, `arXiv:2606.29054` CRC feasibility bounds,
  and `arXiv:2603.24704` SCoRE e-value selective-risk bounds.

## Complete cost and hardware requirements

`Exp9337` uses the original first 20 `TEST` qids (60 siblings), three fresh
processes, seed `776108`, probability parity `atol=1e-5 / rtol=1e-4`, and exact
typed decisions. Separate cold load, warm uncached raw-text verification, and
cached-feature head costs, plus durable online proposal/guard/fsync/recovery
costs. Compute Amdahl ceilings `1/(1-f)` from measured nonoverlapping fractions
only (`f >= 0.99` for 100x, `f >= 0.90` for 10x; unknown fractions stay unknown).

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 16 consumer shards, validation remediation, 1,226+ node validation union, Victris depth-limited CFR+ opponent-mixture search, small-head fitting, bootstrap, conformal/SCoRE bounds, and durable updates; stream vocabulary stats and write large tables to hashed sidecars. |
| Private disk | At least 2 GiB free for designated raw vectors, hashed sidecars, checkpoints, and logs; verify before model runs. |
| GPU0 RTX 3090 24 GB | Verify CUDA offload via `cached_current_model(gpu_index=0)` under the existing lease. Five model tasks run serially; leave GPU1 untouched. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0`. |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`); absent wheel qualifies `Exp9328` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches). |
| KV260 | Preserve qualified Ising fabric at `k_max <= 5`; dense Qwen forwards and spline updates require distinct kernels. |
| PolarFire | Preserve qualified Linux CPU dispatch only; no fabric speedup claim. |
| GateMate | Preserve unchanged physical/JTAG `0xffffffff` blocker; no repeated identical probe. |
| Wishlist / leads | `2608.00859` (SparseKAN ZCU104), `2512.18921` (Concurrent FPGA KAN), `2508.17440` (k-local Ising/KAN), `AndresCdo/kan-rust`, `FhG-IISB/foundax`, `Magic-Man-us/RustPhysicsEngine`, `2611.20248`, `2611.08072`, `2512.12850` (KANELÉ), Extropic Z1/XTR-0, NPU, and larger FPGAs stay future operation-mapping leads until access and matching bottlenecks are measured. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at
each phase boundary, before and after minute-scale calls, inside long loops,
and supervised 60-second heartbeats so every silence gap stays below 600 seconds.
Files over 200 lines must be written in chunks of at most 200 lines with progress
messages between calls. Each task stops measurement by 3300 seconds, reserving
1200 seconds for verification and 300 seconds for publication within the
4800-second hard cap.

`Exp9325`–`Exp9327` use Claude Opus (`max_turns=100`) for historical root
isolation, five-defect validation remediation, and complete validation
coordination. Formulaic runtime, sharded forward collection, and admission
(`Exp9329`–`Exp9333`) use Codex `gpt-6.1-sol`. Scientific analysis, Victris
depth-limited CFR+ opponent-mixture search, continuous learning, complete cost,
and reconciliation (`Exp9328`, `Exp9334`–`Exp9338`) use Claude Sonnet. All five
GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with
`model_load_no_generation` (2-second floor, `generated_tokens=0`); all nine CPU
tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini
tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9325`, `Exp9328`,
and `Exp9338` have no structured upstream gate; `Exp9330`–`Exp9332` share
independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9325-contract | None; authenticate own inputs |
| exp9326-validation-remediation | exp9325-contract.contract_ready_score; exp9325-contract.replay_authority_ready_score |
| exp9327-forward-qualification | exp9326-validation-remediation.shard_remediation_ready_score |
| exp9328-victris-cfr-opponent-search | None; authenticate own inputs |
| exp9329-logit-runtime | exp9327-forward-qualification.forward_validation_ready_score; exp9325-contract.static_methods_ready_score |
| exp9330-logits-a | exp9325-contract.source_ready_score; exp9329-logit-runtime.logit_runtime_ready_score; exp9329-logit-runtime.shard_feasible_score |
| exp9331-logits-b | exp9325-contract.source_ready_score; exp9329-logit-runtime.logit_runtime_ready_score; exp9329-logit-runtime.shard_feasible_score |
| exp9332-logits-c | exp9325-contract.source_ready_score; exp9329-logit-runtime.logit_runtime_ready_score; exp9329-logit-runtime.shard_feasible_score |
| exp9333-logit-admission | exp9330-logits-a.logits_a_ready_score; exp9331-logits-b.logits_b_ready_score; exp9332-logits-c.logits_c_ready_score |
| exp9334-static-energy | exp9333-logit-admission.admission_ready_score; exp9325-contract.static_methods_ready_score |
| exp9335-delayed-learning | exp9333-logit-admission.admission_ready_score; exp9325-contract.online_methods_ready_score |
| exp9336-decision-audit | exp9333-logit-admission.admission_ready_score |
| exp9337-complete-cost | exp9329-logit-runtime.logit_runtime_ready_score |
| exp9338-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9325 through Exp9338, in this exact order. Each path is a
distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9325-contract | results/experiment_9325_v793_contract.json |
| 2 | 1 | exp9326-validation-remediation | results/experiment_9326_v793_validation_remediation.json |
| 3 | 1 | exp9327-forward-qualification | results/experiment_9327_v793_forward_qualification.json |
| 4 | 1 | exp9328-victris-cfr-opponent-search | results/experiment_9328_v793_victris_cfr_opponent_search.json |
| 5 | 2 | exp9329-logit-runtime | results/experiment_9329_v793_logit_runtime.json |
| 6 | 2 | exp9330-logits-a | results/experiment_9330_v793_logits_a.json |
| 7 | 2 | exp9331-logits-b | results/experiment_9331_v793_logits_b.json |
| 8 | 2 | exp9332-logits-c | results/experiment_9332_v793_logits_c.json |
| 9 | 2 | exp9333-logit-admission | results/experiment_9333_v793_logit_admission.json |
| 10 | 3 | exp9334-static-energy | results/experiment_9334_v793_static_energy.json |
| 11 | 3 | exp9335-delayed-learning | results/experiment_9335_v793_delayed_learning.json |
| 12 | 3 | exp9336-decision-audit | results/experiment_9336_v793_decision_audit.json |
| 13 | 4 | exp9337-complete-cost | results/experiment_9337_v793_complete_cost.json |
| 14 | 4 | exp9338-capstone | results/experiment_9338_v793_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below
and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field
existence, four-field `prior_failures` compliance, operation-accurate model
metadata, and all roadmap linters (`exclusion_manifest_lint.py`,
`harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`).
Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.11.793
milestone_title: Isolate V792 Replay Root, Five-Defect Validation Remediation, Victris Depth-Limited CFR Opponent-Mixture Search, and Human Energy Decisions
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9325-contract
  title: 'Exp9325: Isolate V792 historical root, qualify sixteen consumer shards with compact sidecars, and bind fourteen matching V793 tasks'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9325_v793_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
  - experiment_id: exp9311-contract
    verdict: complete_blocked_v792_contract
    addressed_by: Exp9311 passed replay_authority_ready_score=1 across all 14 consumer shards, source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1, and required_checks_passed=True. It blocked solely because V792 shipped 4 YAML tasks against a stale V790 design document. V793 programmatically writes both matching 14-task files together (exp9325-exp9338) with verified object/table/brace parity, isolates V792, raises v788_contract_b deadline to 1800s, and adds v792 shards (16 total).
    retire_if_same_verdict: true
  - experiment_id: exp9297-contract
    verdict: complete_blocked_v791_contract
    addressed_by: Exp9297 failed for two exact reasons — V791 shipped only 9 YAML tasks against a stale V790 design doc, and direct_consumers_v788_contract timed out at 1200.06s (28 of 29 tests passed). V792 writes both matching 14-task files together and splits direct_consumers_v788_contract into two disjoint fast node-list shards (part a and part b) while isolating V791 into dedicated contract and victris shards (14 fast shards total).
    retire_if_same_verdict: true
  - experiment_id: exp9283-contract
    verdict: complete_disqualified_v790_contract
    addressed_by: Retain prior failure. Exp9283 timed out on direct_consumers_v788; Exp9311 splits v788_contract into two fast disjoint shards and isolates V780-V791 historical roots.
    retire_if_same_verdict: true
  - experiment_id: exp9241-contract
    verdict: complete_blocked_v787_contract
    addressed_by: Retain prior failure. Exp9311 keeps compact hashed sidecars (<10 MB primary), exact owned_changed_paths parity, and 14 balanced consumer shards.
    retire_if_same_verdict: true
  - experiment_id: exp9227-contract
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Commit 5930e6195a cleared smart pre-test skips and V792 embeds all 14 tasks verbatim.
    retire_if_same_verdict: true
  - experiment_id: exp9222-contract
    verdict: complete_blocked_v785_contract
    addressed_by: Retain prior failure. V792 mechanically verifies exact 14-task object and table parity across both contract files.
    retire_if_same_verdict: true
  - experiment_id: exp9208-contract
    verdict: complete_disqualified_v784_contract
    addressed_by: Retain prior failure. Exp9311 splits v788_contract into two disjoint shards and isolates V780-V791 historical roots.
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
    addressed_by: Retain prior failure. V792 preserves V791 queue bytes and embeds research-roadmap-next.yaml verbatim inside research-roadmap-vNEXT.md.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation after Exp9311 passed replay_authority_ready_score=1 (14/14 consumer shards) and blocked solely on V792 4-vs-14 planner truncation; V793 programmatically emits exact matching 14-task files and isolates generation 792.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. In V792, Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee, 7.57 MB) passed ALL 14 consumer shards (replay_authority_ready_score=1), source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1, owned_tests, ruff, mypy, spec_coverage, and required_checks_passed=True. Splitting direct_consumers_v788_contract into part_a (405.5s) and part_b (1013.8s) eliminated the V790/V791 1200s consumer timeout. Exp9311 blocked on contract_ready_score=0 for ONE exact reason: the V792 planner wrote only 4 tasks (exp9311-exp9314) into research-roadmap.yaml and left openspec/change-proposals/research-roadmap-vNEXT.md stale at V790 (sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177). V793 fixes that defect completely: both research-roadmap-vNEXT.md and research-roadmap-next.yaml contain the exact same 14 ordered tasks (exp9325-exp9338) with verified byte-for-byte embedded YAML, table, and brace-encoding parity. Exp9325 isolates V792 (openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml sha256:a4571bd4679c5e0b8bcdde184900f9749acaa961c69a808ae4670a9e8e06f468), raises direct_consumers_v788_contract_b deadline from 1200s to 1800s for headroom, and adds direct_consumers_v792_contract (deadline=1800) and direct_consumers_v792_victris (deadline=1200) for 16 bounded shards total. No independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v790-preserved-20261121.md; openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/protocol_owners.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v792_contract.py; python/carnot/reporting/v792_contract_evidence.py; results/experiment_9311_v792_contract.json; results/experiment_9312_validation_remediation.json; results/experiment_9314_v792_victris_td_calibration_replay.json; results/experiment_9297_v791_contract.json; results/experiment_9300_v791_victris_conformal_belief_bot.json; results/experiment_9296_v790_capstone.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; tests/python/test_v792_contract_9311.py; tests/python/test_victris_td_calibration_9314.py; research-roadmap.yaml

    TASK:

    Exp9325: Isolate V792 historical root, qualify sixteen consumer shards with compact sidecars, and bind fourteen matching V793 tasks. Deliver results/experiment_9325_v793_contract.json. Implement scripts/experiments/experiment_9325_v793_contract.py, python/carnot/reporting/v793_contract.py, and python/carnot/reporting/v793_contract_evidence.py using existing seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact inputs, immutable producer hashes and named gate operands. Check CPU, memory, private free disk and required tools. Record missing_file, missing_field and observed zero separately in gate_check_summary. External absence is terminal blocked, never partial. Do not repin historical evidence to mutable checkout bytes.

    3. Before implementation use rg to inspect every caller. Confirm REQ-REPORT-9325-V793 and SCENARIO-REPORT-9325-V793 in openspec/capabilities/research-reporting/spec.md, extend the spec first, then add failing controls before code (including primary-JSON compactness <10 MB, owned_changed_paths coverage-list parity, disjoint split V788-contract shards, isolated V792 historical root controls, and exact 14-task V793 parity controls).

    4. Authenticate V792 primaries without copying bulky inline arrays: Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee, contract_ready_score=0, replay_authority_ready_score=1, source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1), Exp9312 (sha256:c7819ea84a48e67a38576eadeda00f89a37fa29c1329927c44f68c195ffe3057, blocked_gate_check_failed), and Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9, victris_td_calibration_ready_score=1). Preserve V791 Exp9297 (sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c)/Exp9298 (sha256:b7b973efc843ee1e122a948ab2daed9f82ca73a8fde3f12f1fceee74d286638c)/Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80), V790 Exp9296 (sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8), and V789 Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831)/Exp9271 (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1) as immutable historical facts.

    5. Add generation 792 to python/carnot/reporting/historical_contract_inputs.py using the preserved V792 active queue (openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml sha256:a4571bd4679c5e0b8bcdde184900f9749acaa961c69a808ae4670a9e8e06f468), the V790 design doc V792 ran against (openspec/change-proposals/research-roadmap-v790-preserved-20261121.md sha256:0e3a8aa4a99943731f3fb61db720aef24ba4d6e3f0f212414d974453c4466177), and openspec/change-proposals/v792-contract-inputs.json. For suite == contract on generation 792, omit post-run V792 deliverables (experiment_9311, experiment_9312, experiment_9314) so test_v792_contract_9311.py runs cleanly against its exact isolated V792 authority when research-roadmap-vNEXT.md and research-roadmap.yaml advance to V793. Update fixture root resolution in test_v792_contract_9311.py only where needed to read the isolated V792 root without weakening any assertion.

    6. Keep exact owned_changed_paths coverage-list parity in v793_contract.py (pass work[''scope''][''owned_changed_paths''] identically to legacy.lifecycle.measured) and store bulky validation_scope_manifest, validation_obligations, and historical_input_roots tables as hashed sidecars under results/raw/experiment_9325_v793_contract/ so results/experiment_9325_v793_contract.json stays strictly under 10 MB.

    7. Partition direct_consumers in v793_contract.py into sixteen bounded shards with distinct COVERAGE_FILE (.coverage.<shard>) paths: direct_consumers_core, direct_consumers_v782, direct_consumers_v783, direct_consumers_v784, direct_consumers_v785, direct_consumers_v786, direct_consumers_v787, direct_consumers_v788_contract_a (deadline=1200), direct_consumers_v788_contract_b (deadline=1800, raised from 1200 after 1013.8s measured in Exp9311), direct_consumers_v788_capstone, direct_consumers_v789, direct_consumers_v790, direct_consumers_v791_contract (deadline=1800), direct_consumers_v791_victris (deadline=1200), direct_consumers_v792_contract (tests/python/test_v792_contract_9311.py, deadline=1800), and direct_consumers_v792_victris (tests/python/test_victris_td_calibration_9314.py, deadline=1200). Keep verify_v788_contract_partition strict. Keep corpus_prefilter and forward_qualification tests in Exp9326/Exp9327 obligation manifests.

    8. Keep protocol_owners validation strict in fresh cold-replay processes for entropy_reference_protocol, label_ambiguity_protocol, selective_deferral_protocol, and conformal_risk_protocol. Parse the fenced YAML block under Full machine-readable contract in openspec/change-proposals/research-roadmap-vNEXT.md and compare all fourteen complete ordered V793 task objects (exp9325 through exp9338) against the active queue, accepting only conductor literal-brace encoding. Verify V792 preserved queue and V790 preserved design hashes.

    9. Authenticate original Exp9097 human source (300 qids/900 siblings, TRAIN150/CAL50/TEST100, shards 0:100, 100:200, 200:300), Exp9126 static five-arm protocol, Exp9132 online six-arm protocol, Exp9211 target/ambiguity, Exp9225 selective-deferral/spline-support, Exp9244 conformal/CA-OCRC/Mycelium, Exp9258/Exp9272/Exp9286/Exp9300/Exp9314 Victris stack, and Exp9270 lossless corpus prefilter artifacts. Inventory all original 674 validation units plus affected V780-V793 obligations in a hashed sidecar for Exp9326/Exp9327.

    10. Require owned tests, all sixteen partitioned direct-consumer shards, and rejecting tamper/interleaved-replay controls to pass in fresh private processes outside the checkout without PYTHONPATH. Set contract_ready_score=1 and replay_authority_ready_score=1 only when every shard, 100 percent owned statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and E2E-018/021 checks pass.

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

    - protocol_references: source, evaluator labels, static, online, diagnostic, qualified Exp9211/Exp9225/Exp9244/Exp9258/Exp9270/Exp9272/Exp9286/Exp9300/Exp9314 authorities and three shard rosters; principle: Consumers share immutable inputs with exact names.

    - replay_authority_ready_score: integer 0/1; principle: Sixteen split consumer shards, isolated V780-V792 roots, exact coverage file-set parity and fresh-process cold replay must all pass.

    - contract_ready_score: integer 0/1; principle: Exact fourteen-object agreement and passing affected checks establish administrative readiness.

    - source_ready_score: integer 0/1; principle: Original authenticated roles and labels cannot be replaced with mutable bytes.

    - static_methods_ready_score: integer 0/1; principle: Exp9126 five arms and both original bounds remain fixed.

    - online_methods_ready_score: integer 0/1; principle: Exp9132 six arms, recovery and seven bounds remain fixed.

    - historical_input_roots: hashed sidecar reference plus per-suite isolated V780-V792 root summaries; principle: Successor queues cannot contaminate historical test authority or bloat primary JSON.

    - consumer_shard_rows: shard name, test files/nodes, coverage shard path, duration_s, exit_code and passed; principle: Sixteen bounded consumer shards with 1800s headroom on v788_contract_b and v792_contract eliminate timeouts without dropping any test.

    - protocol_owner_rows: protocol, owning configuration, original hash, sidecar and cold-replay outcome; principle: Inherited replay reads its own immutable protocol authority.

    - full_task_objects: fourteen ordered complete objects; principle: A short aspirational task list is not an execution contract.

    - validation_scope_manifest: hashed sidecar reference plus unit counts and code/test hashes for original plus V780-V793 obligations; principle: Contract checks grant no omitted-test credit for Exp9327.

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9325_v793_contract.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9326-validation-remediation
  title: 'Exp9326: Remediate all five measured Exp9271 validation shard defects without weakening any assertion'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9326_v793_validation_remediation.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9325-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9325-contract
    artifact_field: replay_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9312-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Exp9312 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing replay_authority_ready_score=1 (14/14 shards). V793 programmatically emits exact matching 14-task files so Exp9325 passes both gates and Exp9326 executes all five Exp9271 shard remediations cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9298-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Exp9298 skipped in V791 solely because Exp9297 blocked on the V791 9-vs-14 planner mismatch and direct_consumers_v788_contract 1200s timeout. V792 emits matching 14-task files and splits direct_consumers_v788_contract into two fast node-list shards so Exp9311 passes and Exp9312 executes all five Exp9271 shard remediations cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9284-validation-remediation
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9284 skipped in V790 because Exp9283 timed out on direct_consumers_v788. Exp9311 resolves the timeout cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 executed the full 1,226-node union and isolated five exact mechanical shard defects across its 13 failing commands. Exp9312 fixes all five defects cleanly and verifies all 13 previously-failing shards pass individually before Exp9313 runs the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9256-corpus-prefilter
    verdict: complete_disqualified_v788_corpus_prefilter
    addressed_by: Retain prior failure. Exp9270 already achieved corpus_scan_ready_score=1 across all 775,834 files; Exp9312 preserves Exp9270 lossless prefilter parity intact.
    retire_if_same_verdict: true
  - experiment_id: exp9181-validation-loop-repair
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9312 supplies authenticated historical baseline snapshots for Exp9125/Exp9139/Exp9181 pins without relaxing any original SHA256 assertion.
    retire_if_same_verdict: true
  - experiment_id: exp9167-causal-validation
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9312 targets the exact five measured shard failures from Exp9271 rather than repeating an unmeasured validation repair.
    retire_if_same_verdict: true
  - experiment_id: exp9153-measured-validation
    verdict: complete_blocked_validation_prerequisite
    addressed_by: Retain prior failure. Exp9312 resolves the exact 9153 historical byte pin drift via immutable authenticated snapshots.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9312 fixes outside-checkout plugin import of scripts.conductor_gates and preserves all original receipt assertions.
    retire_if_same_verdict: true
  - experiment_id: exp9140-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9312 fixes the validation_schedule_9139 reference_drift that caused all 12 Exp9140 setup errors in Exp9271.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9312-validation-remediation; Exp9312 never ran because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing replay_authority_ready_score=1; V793 fixes contract parity in Exp9325.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9312 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation (replay_authority_ready_score=1 already passed 14/14 shards). Exp9325 now passes exact 14-task parity and isolates V780-V792 roots. In V789, Exp9270 passed corpus_scan_ready_score=1 across all 775,834 JSON files, and Exp9271 ran the entire 1,226-node validation union for the first time (3098.3s, 13 passed / 13 failed commands). Forensic inspection of Exp9271 logs reduced all 13 failing checks to FIVE exact mechanical defects: (1) e2e018_021 outside-checkout ImportError: No module named ''scripts.conductor_gates'' via primary_publication.py:17; (2) missing isolated historical roots for V780/V781 (5 historical_module shards) and post-run V789 deliverable collision in test_v789_contract_9269.py; (3) live-checkout SHA drift on scripts/adversarial_verify.py, scripts/experiments/experiment_9111_v777_forward_evidence.py, and validation_schedule_9139.py affecting 9139/9140/9153/9181; (4) one substrate-precedence mismatch in test_adversarial_verify_exact_source_fixture_7158.py:27 and candidate_rejected in test_v784_contract_9208.py::test_private_cli_and_interleaved_replays; (5) four failures in shard_v781_v782_arc_and_regressions (one matrix row in test_arc_mechanic_routing_9178.py plus missing arc_solver_kit.py coverage scope for 9178/9192). Exp9326 fixes all five defects cleanly without weakening any assertion and proves all 13 previously-failing shards pass before Exp9327 executes the complete 1,226+ node union.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/receipt_qualification_9125.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v789_forward_qualification.py; python/carnot/reporting/validation_schedule_9139.py; python/carnot/reporting/validation_schedule_9153.py; python/carnot/reporting/causal_validation_9181.py; python/carnot/reporting/arc_mechanic_routing_9178.py; tests/python/test_adversarial_verify_exact_source_fixture_7158.py; tests/python/test_v784_contract_9208.py; tests/python/test_v780_contract_9152.py; tests/python/test_v780_capstone_9165.py; tests/python/test_v781_contract_9166.py; tests/python/test_v781_capstone_9179.py; tests/python/test_v781_queue_binding.py; tests/python/test_arc_mechanic_routing_9178.py; tests/python/test_arc_mechanic_routing_9192.py; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json

    TASK:

    Exp9326: Remediate all five measured Exp9271 validation shard defects without weakening any assertion. Deliver results/experiment_9326_v793_validation_remediation.json. Implement scripts/experiments/experiment_9326_v793_validation_remediation.py and targeted module fixes. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate Exp9325 (contract_ready_score==1 and replay_authority_ready_score==1), Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831, corpus_scan_ready_score==1), and Exp9271 (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1). Check CPU, memory, git history access, and private free disk. Missing external inputs write terminal blocked with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9326-V793 and SCENARIO-REPORT-9326-V793 in openspec/capabilities/research-reporting/spec.md, extend the spec first, then write failing reproduction controls for all five Exp9271 defect buckets before editing production code.

    4. Fix Defect 1 (e2e018_021 outside-checkout ImportError): in python/carnot/reporting/primary_publication.py ensure repo ROOT (Path(__file__).resolve().parents[3]) is inserted on sys.path before importing scripts.conductor_gates (without requiring PYTHONPATH or checkout cwd). Verify e2e018_021 runs cleanly outside the checkout with --unset=PYTHONPATH and completes all 19 nodes.

    5. Fix Defect 2 (V780/V781/V789/V790/V791/V792 historical root isolation): wire tests/python/test_v780_capstone_9165.py, test_v780_contract_9152.py, test_v781_capstone_9179.py, test_v781_contract_9166.py, and test_v781_queue_binding.py to read the isolated V780 and V781 roots from historical_contract_inputs.py when research-roadmap-vNEXT.md or research-roadmap.yaml moves past V780/V781, and confirm test_v789_contract_9269.py, test_v790_contract_9283.py, test_v791_contract_9297.py, and test_v792_contract_9311.py pass against their isolated pre-run roots. Preserve every original assertion, hash check, and tamper control.

    6. Fix Defect 3 (historical Exp9125/Exp9139/Exp9153/Exp9181/Exp9140 byte-pin drift): extract the exact historical bytes matching the original pinned SHA256s from git history into immutable authenticated baseline files under results/raw/experiment_9326_v793_validation_remediation/historical_baselines/ (verifying exact SHA256 match for scripts/adversarial_verify.py sha256:232a887591efdb1f2b3e39e8f2c3b199bb10a9458ec713f7191ef33827f22a1f, scripts/experiments/experiment_9111_v777_forward_evidence.py sha256:df472898780fb30373596f5b5cbba225202900f0b051119f44ff799147ff5458, and the original validation_schedule_9139.py hash expected by test_forward_qualification_9140.py). Wire historical-baseline resolution cleanly using the existing hist_floor pattern without changing any expected SHA256 constant.

    7. Fix Defect 4 (7158 substrate precedence + v784 private CLI rejection): inspect scripts/adversarial_verify.py and test_adversarial_verify_exact_source_fixture_7158.py to reconcile deterministic exact_source_fixture_construction precedence without weakening any duration floor; inspect why test_v784_contract_9208.py::test_private_cli_and_interleaved_replays returned refused:candidate_rejected and fix the root cause while keeping every refusal and tamper test strict.

    8. Fix Defect 5 (shard_v781_v782_arc_and_regressions): inspect the exact failing row in arc_mechanic_routing_9178 124-row matrix and fix its root cause without weakening any ordering/mechanic assertion; confirm test_arc_mechanic_routing_9178.py and test_arc_mechanic_routing_9192.py pass with --cov including python/carnot/agentic/arc_solver_kit.py so all selector statements report 100 percent covered.

    9. Verify all 13 previously-failing Exp9271 shards pass individually in fresh subprocesses (with per-shard .coverage.<shard> files and 0 failures/errors/missing/censored nodes) AND confirm Exp9270 lossless corpus prefilter parity tests remain 100 percent green. Keep primary JSON strictly under 10 MB using hashed sidecars under results/raw/experiment_9326_v793_validation_remediation/.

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

    - remediated_shard_rows: shard_name, module_count, completed, failed, missing, censored, duration_s, exit_code, passed; principle: Every previously-failing Exp9271 shard must pass cleanly before Exp9327 runs the full union.

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9326_v793_validation_remediation.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9327-forward-qualification
  title: 'Exp9327: Execute the complete remediated V793 validation union once across disjoint shards'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9327_v793_forward_qualification.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9326-validation-remediation
    artifact_field: shard_remediation_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9313-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Exp9313 skipped in V792 solely because Exp9311 blocked on V792 4-vs-14 planner truncation despite passing replay_authority_ready_score=1. V793 fixes contract parity in Exp9325 and remediates all five Exp9271 shard defects in Exp9326 so Exp9327 executes the complete union once.
    retire_if_same_verdict: true
  - experiment_id: exp9299-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Exp9299 skipped in V791 because Exp9297 blocked on V791 9-vs-14 planner mismatch and direct_consumers_v788_contract timeout. Exp9311 fixes both and Exp9312 remediates all five Exp9271 shard defects so Exp9313 executes the complete union once.
    retire_if_same_verdict: true
  - experiment_id: exp9285-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9285 skipped in V790.
    retire_if_same_verdict: true
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 ran all 1,226 nodes in 3098.3s and isolated five exact mechanical shard defects. Exp9312 fixes and verifies all five defects and all 13 previously-failing shards before Exp9313 executes the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9257-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9270 cleared corpus_scan_ready_score=1 and Exp9312 clears all five Exp9271 shard defects.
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
    addressed_by: Retain prior failure. Exp9311 isolates V780-V791 roots and Exp9312 remediates all 13 failing shards before Exp9313 executes.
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
    addressed_by: Retain prior failure. Exp9313 executes each obligation once with measured elapsed clocks and lossless corpus traversal.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9313 preserves every original assertion and real CLI receipt check.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9313-forward-qualification; Exp9313 never ran because Exp9311 blocked on V792 4-vs-14 planner truncation; V793 fixes contract parity in Exp9325 and remediates all five Exp9271 defects in Exp9326.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9313 skipped in V792 after Exp9311 blocked on V792 4-vs-14 planner truncation (replay_authority_ready_score=1 already passed 14/14 shards). Exp9325 now passes exact 14-task parity across 16 bounded consumer shards, and Exp9326 has fixed and verified all five measured Exp9271 defects. Exp9327 executes the complete original 621 plus 53 V779 nodes and every affected V780-V793 obligation (including Exp9270 lossless corpus traversal, Exp9272/Exp9286/Exp9300/Exp9314 Victris modules, Exp9325 contract, and Exp9326 remediation controls) once under the current revision in parallel disjoint whole-module shards before any frozen Qwen3.8-27B forward task runs.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/v789_forward_qualification.py; python/carnot/reporting/forward_qualification_9140.py; python/carnot/reporting/receipt_qualification_9125.py; tests/python/test_v789_forward_qualification_9271.py; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; results/experiment_9311_v792_contract.json; results/experiment_9314_v792_victris_td_calibration_replay.json

    TASK:

    Exp9327: Execute the complete remediated V793 validation union once across disjoint shards. Deliver results/experiment_9327_v793_forward_qualification.json. Implement scripts/experiments/experiment_9327_v793_forward_qualification.py reusing v789_forward_qualification.py seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9326 shard_remediation_ready_score==1, Exp9325 contract_ready_score==1, Exp9270 corpus_scan_ready_score==1) before dependent work. Check imports, CPU/memory limits and private free disk. Distinguish missing_file, missing_field and observed zero. Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9327-V793 and SCENARIO-REPORT-9327-V793. Extend specs first, then write failing controls before code. Freeze units, exclusions, formulas and the complete obligation union before outcomes.

    4. Freeze the complete union of all 621 original nodes, 53 V779 additions, and all affected V780-V793 obligations (explicitly including test_causal_validation_9181.py, isolated V780-V792 contract/capstone suites, Exp9211, Exp9225, Exp9244, Exp9258, Exp9270, Exp9272, Exp9286, Exp9300, Exp9314, Exp9325, Exp9326, and Exp9327 controls). Store large per-node lists in a hashed sidecar under results/raw/experiment_9327_v793_forward_qualification/ so primary JSON stays strictly under 10 MB. Past completions grant zero current execution credit; no retired task ID is a dependency.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9327_v793_forward_qualification.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9328-victris-cfr-opponent-search
  title: 'Exp9328: Build Victris depth-limited regret-matching energy subgame search and online non-stationary opponent-mixture adapter'
  phase: 1
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 50
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9328_v793_victris_cfr_opponent_search.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9258-victris-energy-bot
    verdict: complete_blocked_arena_sim_wheel_missing
    addressed_by: Exp9258 qualified the baseline Gibbs scorer, Exp9272 qualified the EPO trainer and Gym adapter (victris_trainer_ready_score=1), Exp9286 qualified the K=5 ensemble calibrated selector and K=3 self-play RSI tournament (victris_selfplay_ready_score=1), Exp9300 qualified the fog-of-war belief tracker and online ACI conformal policy (victris_conformal_belief_ready_score=1), and Exp9314 qualified the multi-step TD(lambda) calibrated horizon critic, continual-calibration replay buffer, and replay/Bradley-Terry auditor (victris_td_calibration_ready_score=1, max_tick_ms=0.7515). Exp9328 advances further with real-time depth-limited CFR / regret-matching subgame search (arXiv:2605.19928, 2605.14277) leaf-evaluated by the TD(lambda) calibrated horizon-energy critic plus an online non-stationary opponent-mixture adapter (arXiv:2602.07205) under a strict sub-5ms per-tick CPU budget.
    retire_if_same_verdict: true
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. This ungated Phase 1 CPU research slot advances CLAUDE.md Victris Arena Self-Improvement Floor (MANDATORY — 2026-11-19), Energy-Based Calibrated-Decision Training Floor (MANDATORY — 2026-09-18), and Continuous Self-Learning (FR-11). In V792, Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9) passed victris_td_calibration_ready_score=1 by building the multi-step TD(lambda) calibrated horizon-energy critic (td_calibration.py, Brier 0.1503 -> 0.0085 at H=3), continual-calibration replay buffer (0.7778 vs 0.1111 coverage under shift), corrupted-feedback OCP filter, official-format replay/Bradley-Terry auditor (replay_auditor.py), and standalone zero-LLM bot bundle at 0.7515 ms/tick. One-step greedy energy selection can still be exploited by strategic opponents in simultaneous-move imperfect-information skirmishes. Inspired by our V793 arXiv scan — Real-Time Parallel Counterfactual Regret Minimization (arXiv:2605.19928, May 2026), Parallelizing CFR (arXiv:2605.14277, May 2026), and Online Learning for Uninformed Markov Games: Empirical Nash-Value Regret and Non-Stationarity Adaptation (arXiv:2602.07205, Feb 2026) — Exp9328 extends python/carnot/victris/ with two new modules: (1) subgame_cfr.py, a deterministic depth-limited (depth d in [1, 2], iterations T in [8, 16]) regret-matching / CFR+ subgame solver that uses the Exp9314 TD(lambda) calibrated horizon-energy critic as its leaf evaluator and enforces strict sub-5ms per-tick latency with cyclic-GC-guarded timing; and (2) opponent_mixture.py, a parameter-free online non-stationary opponent-mixture / empirical Nash-value regret adapter that tracks unobserved opponent archetype mixtures strictly from legal observations (stripping untrusted opponent shouts), guards calibration via the Exp9314 replay buffer, exports a deterministic zero-LLM standalone bundle, and runs a 6-generation Bradley-Terry audit comparing v1_exp9258 through v6_exp9328. Never connect to the live ladder, never create accounts or tokens, never modify the game repository, and never fabricate arena_sim matches when the wheel is absent.

    EXISTING CODE TO READ FIRST:

    CLAUDE.md (Victris Arena Self-Improvement Floor); docs/research-notes/victris-arena-rsi-challenge-2026-11-19.md; research-references.md (V792 and V793 planning scans); scripts/victris_offline_harness.py; python/carnot/victris/energy_bot.py; python/carnot/victris/rsi_loop.py; python/carnot/victris/epo_trainer.py; python/carnot/victris/gym_adapter.py; python/carnot/victris/calibrated_selector.py; python/carnot/victris/selfplay_arena.py; python/carnot/victris/belief_tracker.py; python/carnot/victris/conformal_policy.py; python/carnot/victris/td_calibration.py; python/carnot/victris/replay_auditor.py; tests/python/test_victris_td_calibration_9314.py; results/experiment_9258_v788_victris_energy_bot.json; results/experiment_9272_v789_victris_epo_trainer.json; results/experiment_9286_v790_victris_ensemble_selfplay.json; results/experiment_9300_v791_victris_conformal_belief_bot.json; results/experiment_9314_v792_victris_td_calibration_replay.json; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; openspec/capabilities/research-reporting/spec.md; ops/e2e-test-plan.md; scripts/experiment_template.py

    TASK:

    Exp9328: Build Victris depth-limited regret-matching energy subgame search and online non-stationary opponent-mixture adapter. Deliver results/experiment_9328_v793_victris_cfr_opponent_search.json. Implement python/carnot/victris/subgame_cfr.py, python/carnot/victris/opponent_mixture.py, and scripts/experiments/experiment_9328_v793_victris_cfr_opponent_search.py. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: check Python, JAX/NumPy, CPU/memory, private free disk, Exp9258 (sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640), Exp9272 (sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f), Exp9286 (sha256:26f1e36b0334fa56bc03d995b5bd77066b763b33d406e6e353c9f2ee043e36c2), Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80), Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9), and whether arena_sim is importable in .venv (checking CARNOT_ARENA_SIM_WHEEL sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c if set). Never download wheels, touch live ladder URLs, or fabricate arena_sim matches. Do not gate on Exp9325 or any GPU task.

    3. Before implementation inspect callers with rg. Add REQ-VICTRIS-9328-V793 and SCENARIO-VICTRIS-9328-V793 in openspec/capabilities/research-reporting/spec.md, extend the spec first, then write failing unit and CLI controls before code.

    4. Implement python/carnot/victris/subgame_cfr.py: build a deterministic depth-limited regret-matching / CFR+ subgame solver (arXiv:2605.19928, 2605.14277) over compact legal action sets with leaf values supplied by the Exp9314 TD(lambda) calibrated horizon-energy critic plus the Exp9300 fog-of-war belief state. Track per-iteration exploitability / external regret decrease across T in [4, 8, 16] iterations, guard per-tick time.thread_time_ns() latency windows against cyclic GC pauses (using the Exp9314 gc.isenabled() bracket pattern), and enforce strict sub-5ms per-tick latency with zero LLM calls.

    5. Implement python/carnot/victris/opponent_mixture.py: build an online non-stationary opponent-mixture and empirical Nash-value regret adapter (arXiv:2602.07205) using discounted Hedge / exponential-weights updates strictly from legal observation trajectories (completely stripping untrusted opponent shouts), coupled with the Exp9314 continual-calibration replay guard so opponent regime switches do not collapse conformal coverage. Export a deterministic zero-LLM standalone bot bundle (round-trip SHA256 parity verified) and extend the Exp9314 replay/Bradley-Terry auditor to rank all six bot generations (v1_exp9258, v2_exp9272, v3_exp9286, v4_exp9300, v5_exp9314, v6_exp9328).

    6. Execute cleanly under two honest branches: (a) If arena_sim is importable in .venv, run a bounded K=3 non-stationary opponent-switch adaptation round on DEV_SEEDS (0..999), then evaluate all six bot generations ONCE on n=100 HELDOUT_SEEDS (10000..10999) with Wilson CI95, Bradley-Terry ratings, official replay digest verification, regret/exploitability telemetry, and measured tick latency. (b) If arena_sim is absent in .venv, qualify depth-limited CFR+ regret/exploitability convergence, non-stationary opponent-switch adaptation regret vs fixed-prior baseline, continual-calibration coverage retention under switches, untrusted-shout isolation, 6-generation Bradley-Terry ranker convergence and tamper rejection, standalone bundle round-trip hash parity, sub-5ms tick latency, and DEV/HELDOUT split enforcement on deterministic tactical fixtures (explicitly labeled exposure_scope=synthetic_tactical_fixture_not_arena_sim); set victris_cfr_search_ready_score=1, arena_sim_installed=false, heldout_matches_played=0, scientific_effect_measured=false, verdict_class=null, honest_verdict=complete_null_victris_cfr_search_qualified_no_arena_sim, and record the absent arena_sim wheel explicitly in gate_check_summary without claiming real simulator wins.

    7. Run 100 percent owned statement coverage with zero exclusions on python/carnot/victris/subgame_cfr.py, python/carnot/victris/opponent_mixture.py, and scripts/experiments/experiment_9328_v793_victris_cfr_opponent_search.py, plus existing Victris tests (9258, 9272, 9286, 9300, 9314), scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI checks (verifying success/refusal/tamper controls).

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

    - victris_cfr_search_ready_score: integer 0/1; principle: Depth-limited CFR+ exploitability decrease, non-stationary opponent-mixture regret bound, replay coverage retention, 6-generation replay/BT audit, sub-5ms bundle latency and split enforcement must pass 100 percent coverage.

    - arena_sim_installed: boolean; principle: Real simulator availability must be attested by an actual import receipt, never mocked as live play.

    - heldout_matches_played: integer; principle: Held-out win rates require real arena-sim replays on HELDOUT_SEEDS; zero when simulator wheel is absent.

    - scientific_effect_measured: boolean; principle: True only when real held-out arena-sim matches ran against unseen opponents; false on method qualification without arena-sim.

    - cfr_convergence_rows: depth, iterations, initial_exploitability, final_exploitability, leaf_eval_count, max_tick_ms; principle: Subgame CFR+ convergence and latency bounds must be reproducible from per-scenario trajectories.

    - opponent_shift_rows: regime_id, switch_tick, fixed_prior_regret, adaptive_mixture_regret, coverage_with_replay, shout_ignored; principle: Non-stationary opponent adaptation must remain observation-only and preserve calibration coverage.

    - replay_audit_rows: version_id, replay_digest, deterministic_match, tamper_rejected, bradley_terry_rating, bt_ci95, max_tick_ms; principle: Six-generation official-format replay integrity and Bradley-Terry ranking cannot rely on unverified claims.

    - standalone_bundle_reference: path, sha256, roundtrip_exact_match, zero_llm_calls, max_tick_ms; principle: Exported bot bundles must be deterministic, self-contained and strictly under 5ms per tick.

    - heldout_summary: opponent, n, wins, draws, win_rate, ci95, baseline_win_rate, max_tick_ms; principle: Held-out evaluation runs once on unseen seeds with Wilson intervals.

    - site_rules_checks: live_ladder_contacted=false, game_repo_modified=false, opponent_shout_ignored=true, dev_heldout_disjoint=true; principle: Site rules and anti-cheat boundaries are mechanically checked.

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9328_v793_victris_cfr_opponent_search.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9329-logit-runtime
  title: 'Exp9329: Qualify frozen Qwen forwards and all three shard budgets'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9329_v793_logit_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9327-forward-qualification
    artifact_field: forward_validation_ready_score
    op: ==
    value: 1
  - upstream: exp9325-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9301-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Exp9301 skipped in V791 after Exp9297 blocked on planner mismatch and v788 timeout; V792 Exp9311 passed replay_authority_ready_score=1 (14/14 shards) and V793 fixes contract parity in Exp9325 so Exp9326-Exp9327 unblock Exp9329.
    retire_if_same_verdict: true
  - experiment_id: exp9287-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9287 skipped in V790 on v788 timeout, now eliminated by Exp9311 split shards.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9301-logit-runtime; V792 Exp9311 cleared replay_authority_ready_score=1 (14/14 shards) and V793 fixes contract parity so Exp9326-Exp9327 unblock Exp9329.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9301 skipped in V791 and V792 did not reach Phase 2 due to planner truncation despite Exp9311 passing replay_authority_ready_score=1 (14/14 shards). After Exp9325-Exp9327 qualify matching 14-task parity, isolated V780-V792 roots, five remediated shard defects, and the complete validation union, Exp9329 qualifies frozen unsloth/Qwen3.8-27B-GGUF teacher-forced forwards on GPU0 and projects all three 100-qid shard budgets. The original human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/embedding_runtime_9098.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9098_v776_embedding_runtime.json; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9329: Qualify frozen Qwen forwards and all three shard budgets. Deliver results/experiment_9329_v793_logit_runtime.json. Implement scripts/experiments/experiment_9329_v793_logit_runtime.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0. model_load_no_generation has a 2-second floor; do not add token generation or duration padding.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9327 forward_validation_ready_score==1 and Exp9325 static_methods_ready_score==1). Check imports, CPU/memory limits and private free disk (>=2 GiB). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M; verify GGUF embedded tokenizer via llama.cpp (never AutoTokenizer), GPU0 lease, free VRAM and llama_supports_gpu_offload()==True. Pin GGUF and llama.cpp build hashes. Leave GPU1 untouched. Any missing resource writes terminal blocked_no_run with gate_check_summary; no download or small-model fallback.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9329-V793 and SCENARIO-REPORT-9329-V793, extend specs first, and write failing controls before code.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9329_v793_logit_runtime.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9330-logits-a
  title: 'Exp9330: Collect complete frozen Qwen logit shard A'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9330_v793_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9325-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9329-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9329-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9302-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Exp9302 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329 unblock shard A.
    retire_if_same_verdict: true
  - experiment_id: exp9288-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard A never executed in V790.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9302-logits-a; shard A never executed and V793 fixes contract parity after Exp9311 cleared 14/14 consumer shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard A skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9325-Exp9329 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9330 collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 0:100 (100 qids, 300 answers). The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9330: Collect complete frozen Qwen logit shard A. Deliver results/experiment_9330_v793_logits_a.json. Implement scripts/experiments/experiment_9330_v793_logits_a.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9325 source_ready_score==1, Exp9329 logit_runtime_ready_score==1 and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9330-V793 and SCENARIO-REPORT-9330-V793, extend specs first, and write failing controls before code.

    4. Authenticate shard A from Exp9325: lexical qid indices 0:100, 100 qids and all three siblings (300 answers). Preserve original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Retain designated raw full-vocabulary vectors for the global first 20 lexical qids, all siblings, first 8 answer positions. Keep per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9330_v793_logits_a/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty forwards, exact model custody and all required fields for logits_a_ready_score=1. Share one collector module across Exp9330, Exp9331 and Exp9332.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9330_v793_logits_a.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9331-logits-b
  title: 'Exp9331: Collect complete frozen Qwen logit shard B'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9331_v793_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9325-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9329-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9329-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9303-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Exp9303 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329 unblock shard B.
    retire_if_same_verdict: true
  - experiment_id: exp9289-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard B never executed in V790.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9303-logits-b; shard B never executed and V793 fixes contract parity after Exp9311 cleared 14/14 consumer shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard B skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9325-Exp9329 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9331 collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 100:200 (100 qids, 300 answers). The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9331: Collect complete frozen Qwen logit shard B. Deliver results/experiment_9331_v793_logits_b.json. Implement scripts/experiments/experiment_9331_v793_logits_b.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9325 source_ready_score==1, Exp9329 logit_runtime_ready_score==1 and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9331-V793 and SCENARIO-REPORT-9331-V793, extend specs first, and write failing controls before code.

    4. Authenticate shard B from Exp9325: lexical qid indices 100:200, 100 qids and all three siblings (300 answers). Preserve original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9331_v793_logits_b/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty forwards, exact model custody and all required fields for logits_b_ready_score=1. Reuse the shared collector module from Exp9330.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9331_v793_logits_b.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9332-logits-c
  title: 'Exp9332: Collect complete frozen Qwen logit shard C'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9332_v793_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9325-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9329-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9329-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9304-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Exp9304 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9329 unblock shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9290-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Shard C never executed in V790.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9304-logits-c; shard C never executed and V793 fixes contract parity after Exp9311 cleared 14/14 consumer shards.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard C skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9325-Exp9329 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9332 collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 200:300 (100 qids, 300 answers). The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9332: Collect complete frozen Qwen logit shard C. Deliver results/experiment_9332_v793_logits_c.json. Implement scripts/experiments/experiment_9332_v793_logits_c.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9325 source_ready_score==1, Exp9329 logit_runtime_ready_score==1 and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9332-V793 and SCENARIO-REPORT-9332-V793, extend specs first, and write failing controls before code.

    4. Authenticate shard C from Exp9325: lexical qid indices 200:300, 100 qids and all three siblings (300 answers). Preserve original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9332_v793_logits_c/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty forwards, exact model custody and all required fields for logits_c_ready_score=1. Reuse the shared collector module from Exp9330.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9332_v793_logits_c.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9333-logit-admission
  title: 'Exp9333: Admit the exact full cohort and retain separate fit views'
  phase: 2
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9333_v793_logit_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9330-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9331-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9332-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9305-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Exp9305 skipped in V791; V792 Exp9311 cleared 14/14 consumer shards and V793 fixes contract parity so Exp9325-Exp9332 unblock exact 900-answer admission.
    retire_if_same_verdict: true
  - experiment_id: exp9291-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Cohort admission never executed in V790.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9305-logit-admission; exact cohort admission never executed and V793 fixes contract parity.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Logit admission skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9330-Exp9332 collect all three 100-qid shards, Exp9333 joins the exact 900-answer / 300-qid human cohort, verifies raw-vector recomputation, and emits separate static and online feature views without model calls.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; results/experiment_9126_v778_logit_methods.json; results/experiment_9132_v778_online_methods.json

    TASK:

    Exp9333: Admit the exact full cohort and retain separate fit views. Deliver results/experiment_9333_v793_logit_admission.json. Implement scripts/experiments/experiment_9333_v793_logit_admission.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9330 logits_a_ready_score==1, Exp9331 logits_b_ready_score==1, Exp9332 logits_c_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9333-V793 and SCENARIO-REPORT-9333-V793, extend specs first, and write failing controls before code.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9333_v793_logit_admission.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9334-static-energy
  title: 'Exp9334: Train the five fixed human energy decision arms'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 60
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9334_v793_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9333-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9325-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9292-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Exp9292 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks so Exp9325-Exp9333 unblock static energy fitting.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9292-static-energy; static training never executed and V793 emits all 14 matching tasks.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Static calibrated-decision energy training (CLAUDE.md Energy-Based Calibrated-Decision Training Floor) skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9333 admits the exact 900-answer feature views, Exp9334 fits the five frozen binary Gibbs energy arms from Exp9126 on TRAIN150, calibrates temperature on CAL50, and seals all TEST100 typed decisions (accept/reject/escalate) before evaluator access.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9334: Train the five fixed human energy decision arms. Deliver results/experiment_9334_v793_static_energy.json. Implement scripts/experiments/experiment_9334_v793_static_energy.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9333 admission_ready_score==1 and Exp9325 static_methods_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9334-V793 and SCENARIO-REPORT-9334-V793, extend specs first, and write failing controls before code.

    4. Use the frozen seven features and five arms: prevalence, probability+length logistic, raw-energy logistic, combined logistic, and combined with whole-qid TRAIN donor labels. Treat each classifier as a binary Gibbs energy E(0)=0, E(1)=-theta.phi, p(error)=sigmoid(theta.phi). Keep original TRAIN150/CAL50/TEST100 roles, ridge 0.01, zero start, L-BFGS-B maxiter 2000, gtol 1e-7, ftol 1e-12, and gradient infinity norm <= 1e-6.

    5. Fit imputation and scaling on TRAIN150 only. Select CAL50 temperature over [0.5, 1, 2, 4] with ascending tie-break. Emit accept at p(error)<=0.1, reject at p(error)>=0.9, otherwise escalate. Retain empty-answer escalation slots. Do not use generator identity or evaluator masks as features.

    6. Seal all per-answer TEST probabilities, raw logits and typed decisions before evaluator access. Record actual changed donor-label counts rather than assuming every label changed. Emit static_predictions_ready_score=1 from completeness, convergence and provenance only; retain fitted parameters and transforms for Exp9337 service replay.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9334_v793_static_energy.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9335-delayed-learning
  title: 'Exp9335: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and stability-plasticity shadows'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9335_v793_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9333-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9325-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9293-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Exp9293 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks and adds non-interfering SCoRE e-value selective-risk (arXiv:2603.24704) and continual-calibration coverage-collapse/corrupted-feedback (arXiv:2604.23987, 2605.20515) shadow telemetry.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9293-delayed-learning; continuous delayed learning never executed and V793 emits all 14 matching tasks.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Continuous self-learning (FR-11) skipped in V789 after Exp9271 failed on five mechanical shard defects. Both Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) are qualified. Once Exp9333 admits the exact 900-answer online feature view, Exp9335 executes the unchanged six frozen delayed-learning arms from Exp9132 with genuine E2E-020 hard-exit recovery, plus non-interfering Exp9225 selective-deferral, Exp9244 CA-OCRC capacity-constrained, arXiv:2610.10829 partial-verification label-cost, and arXiv:2611.23427 stability-versus-plasticity shadow streams.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/online_methods_runner_9132.py; python/carnot/memory/human_online_9099.py; python/carnot/reporting/conformal_risk_9244.py; tests/python/test_hard_exit_learning_qualification_8206.py; results/experiment_9132_v778_online_methods.json; results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9335: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and stability-plasticity shadows. Deliver results/experiment_9335_v793_delayed_learning.json. Implement scripts/experiments/experiment_9335_v793_delayed_learning.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9333 admission_ready_score==1 and Exp9325 online_methods_ready_score==1). Independently authenticate Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) for shadow streams; missing shadow authority blocks only its own shadow branch, not the primary six arms.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9335-V793 and SCENARIO-REPORT-9335-V793, extend specs first, and write failing controls before code.

    4. Reuse Exp9132 exactly: original 100-group initialization, ten disjoint five-qid streams from the other 50 TRAIN groups, CAL50 operational guard and TEST100 research retention. Fit transforms on initialization only. Keep the fixed 57-column cubic B-spline basis and six primary arms: frozen spline, adaptive spline, bias-only spline, adaptive linear, donor-label spline and temperature-only spline.

    5. Apply original AdaGrad 0.05, L2 clip 1.0, anchor 0.01, donor map and temperature bounds [log(0.5), log(4)]. Seal all 18 sibling/arm predictions for group g before releasing g-1 labels. Guard promotion once per released qid using CAL50 only (Brier increase <= 0.005 and classification-error increase <= 0 vs initialization). TEST100 retention never chooses an update.

    6. Persist predictions, parameters, accumulators, temperature, pending feedback and acknowledgments atomically. Run real hard-exit children at prediction fsync, feedback receipt and state replacement under E2E-020; require exact uninterrupted/resumed state and prediction equality.

    7. In separate non-interfering shadow copies (never writing into primary states), replay adaptive_spline and temperature_only_spline under (a) Exp9225 frozen selective-deferral regimes (escalation_only 0.1 < p < 0.9 and audited_deferral at alpha in [0.10, 0.25]), (b) Exp9244 frozen CA-OCRC capacity-constrained delayed-feedback tracking (capacities C in [1, 2, 5], delays in [1, 3], seed 787245, IPW inclusion probabilities pi_i), (c) descriptive partial-verification label-cost accounting (arXiv:2610.10829) recording exact fraction of labels queried vs preserved conformal sets, and (d) descriptive stability-versus-plasticity update telemetry (arXiv:2611.23427) logging per-update L2 parameter shift on spline vs bias/temperature blocks paired with label-free retained-TEST prediction drift without inspecting TEST labels. Seal all shadow streams separately for Exp9336.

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

    - shadow_ca_ocrc_prediction_reference: capacity-constrained C in [1, 2, 5] delayed-feedback IPW shadow streams keyed to Exp9244 seed 787245 plus partial-verification label-query counts (arXiv:2610.10829), stability-plasticity block-shift logs (arXiv:2611.23427), SCoRE generalized e-value selective-risk trajectories (arXiv:2603.24704), and coverage-collapse/corrupted-feedback shadow logs (arXiv:2604.23987, arXiv:2605.20515); principle: Shadow tracking cannot alter primary states or promotion.

    - retention_prediction_reference: initial and post-update TEST predictions; principle: Repeated evaluation does not create new independent questions.

    - raw_logit_reference: initial and per-update pre/post logits keyed by stream, released qid, update, arm, qid, sibling and state hash; principle: Scale diagnostics require original logits, not inversion of clipped probabilities.

    - durable_state_reference: all state, release, proposal, rejection and acknowledgment rows; principle: Learning must survive real process failure without data loss.

    - recovery_rows: actual exit codes, state hashes and prediction equality; principle: A simulated exception is not hard-exit recovery.

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9335_v793_delayed_learning.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9336-decision-audit
  title: 'Exp9336: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification and rare-error bounds'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9336_v793_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9333-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9294-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Exp9294 skipped in V790 and V791/V792 truncated before Phase 3; V793 emits all 14 matching tasks and adds descriptive CRC pre-deployment feasibility/phase-diagram bounds (arXiv:2606.29054) and SCoRE e-value selective-risk diagnostics (arXiv:2603.24704).
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9294-decision-audit; the audit never executed and V793 emits all 14 matching tasks.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. The decision audit skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9333 admits the exact 900-answer feature views, Exp9336 independently audits Exp9334 static predictions, Exp9335 primary and shadow online predictions, exact Brier moments, secondary CES ranking, qualified Exp9211 target-identifiability and label-ambiguity envelopes, qualified Exp9225 selective-deferral IPW risk and B-spline support-density calibration slices, qualified Exp9244 cluster-valid conformal accepted-risk bounds, CA-OCRC IPW risk, and Mycelium provenance slices, plus descriptive partial-verification label savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic information-cost floors (arXiv:2611.20248).

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/human_contrast_9141.py; python/carnot/reporting/conformal_risk_9244.py; python/carnot/verify/restricted_decision_audit_8210.py; results/experiment_9211_v784_label_ambiguity.json; results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9336: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification and rare-error bounds. Deliver results/experiment_9336_v793_decision_audit.json. Implement scripts/experiments/experiment_9336_v793_decision_audit.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9333 admission_ready_score==1). Check Exp9334 static_predictions_ready_score and Exp9335 online_predictions_ready_score independently; audit either complete branch even if the other is absent or blocked. Independently authenticate Exp9211, Exp9225 and Exp9244 authorities; missing secondary authority blocks only its own secondary branch.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9336-V793 and SCENARIO-REPORT-9336-V793, extend specs first, and write failing controls before code.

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

    - conformal_risk_rows: arm, alpha_risk, accepted_qids, empirical_accepted_error, cluster_clopper_pearson_upper, cluster_evalue_upper, crc_feasibility_pass_2606_29054, score_evalue_selective_upper_2603_24704, provenance_slice; principle: Finite-sample risk guarantees require independent question-cluster denominators.

    - ca_ocrc_audit_rows: arm, capacity, delay, naive_risk, ipw_risk, corrupted_envelope_lo, corrupted_envelope_hi, partial_verification_label_fraction, stability_plasticity_ratio, rare_error_info_floor_nats; principle: Descriptive tracking and thermodynamic bounds never override primary learning bounds.

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9336_v793_decision_audit.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9337-complete-cost
  title: 'Exp9337: Measure complete service costs and operation-matched hardware limits'
  phase: 4
  track: hardware
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9337_v793_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9329-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9295-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Exp9295 skipped in V790 and V791/V792 truncated before Phase 4; V793 emits all 14 matching tasks and records V793 hardware leads (arXiv:2608.00859 SparseKAN, 2512.18921 FPGA KAN, 2508.17440 k-local Ising/KAN, AndresCdo/kan-rust, FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine) as future operation-mapping leads.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9295-complete-cost; complete-cost timing never executed and V793 emits all 14 matching tasks.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Complete-service cost measurement skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9329 qualifies frozen unsloth/Qwen3.8-27B-GGUF forwards on GPU0, Exp9337 times every eligible raw-text verification and durable continuous-learning service end-to-end and maps measured nonoverlapping component fractions to actual supported hardware operations (preserving KV260 k_max<=5, PolarFire CPU, GateMate JTAG blocker, and V789/V793 literature leads: 2611.20248 Logarithmic Thermodynamic Cost, 2611.08072 Coupled Ising Curvature, NoahBSchwartz/Optimal_KAN_Abstractions, d2k-daniel/KAN_Analysis, zachbe/digial-ising, 2512.12850 KANELÉ LUT-KAN FPGA, 2607.00170 Scaling Up Thermodynamic AI, 2610.03972 Ising Machines Review, 2609.15439 Online Local Thermodynamic Learning, 2611.17309 CRAM, and Extropic Z1/XTR-0).

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/complete_cost_9150.py; python/carnot/reporting/online_methods_9132.py; research-hardware-wishlist.md; ops/known-issues.md

    TASK:

    Exp9337: Measure complete service costs and operation-matched hardware limits. Deliver results/experiment_9337_v793_complete_cost.json. Implement scripts/experiments/experiment_9337_v793_complete_cost.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9329 logit_runtime_ready_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9337-V793 and SCENARIO-REPORT-9337-V793, extend specs first, and write failing controls before code.

    4. Inventory exact source, admission, static (Exp9334) and online (Exp9335) readiness. Measure each eligible service independently; scientific benefit is not a timing prerequisite. If no service is eligible, write terminal blocked evidence with exact gate_check_summary.

    5. Use original first 20 TEST qids / all 60 siblings, three fresh processes, and order seed 776108. Match scientific probabilities within atol 1e-5 / rtol 1e-4 and typed decisions exactly. Separate cold load, warm uncached raw-text verification, and cached-feature head timing, including tokenization, GPU forwards, transfers, float64 statistics, transforms, scores and serialization.

    6. For available online service, time initialization, proposals, all CAL guard scans, rejected updates, atomic write/fsync, acknowledgment, final drain, and E2E-020 recovery across all six arms. Preserve censored units and complete denominators.

    7. Map measured nonoverlapping component fractions to CPU, GPU, and future native/FPGA/TSU kernels. Compute Amdahl ceilings 1/(1-f) from actual measured fractions only (noting f>=0.99 for 100x and f>=0.90 for 10x; unknown fractions stay unknown). Preserve KV260 k_max<=5 Ising fabric boundary, PolarFire Linux CPU boundary, and GateMate unchanged physical/JTAG 0xffffffff blocker (no repeated identical probe). Record 2611.20248, 2611.08072, Optimal_KAN_Abstractions, KAN_Analysis, digial-ising, 2512.12850, 2607.00170, 2610.03972, 2609.15439, 2611.17309, 2608.00859 (SparseKAN ZCU104), 2512.18921 (Concurrent FPGA KAN), 2508.17440 (k-local Ising/KAN), AndresCdo/kan-rust, FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine, and Extropic Z1/XTR-0 honestly as future operation-mapping leads only, never as local measurements or speedup claims.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9337_v793_complete_cost.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9338-capstone
  title: 'Exp9338: Reconcile fourteen V793 outcomes and exact continuation boundaries'
  phase: 4
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.793
  deliverable: results/experiment_9338_v793_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9296-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Exp9296 reconciled V790 outcomes; V791 and V792 truncated before their capstones. Exp9338 unconditionally reconciles all 14 NEW V793 outcomes (Exp9325-Exp9338) while preserving V790 Exp9296, V791 Exp9297/9300, and V792 Exp9311/9314 as immutable facts.
    retire_if_same_verdict: true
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
  operator_override: '2026-05-29 operator directive (standing): routine milestone transition vs exp9296-capstone; unconditional reconciliation of fourteen NEW V793 outcomes across V780-V792 isolated roots, five-defect validation remediation, full validation union, Victris depth-limited CFR opponent-mixture search, frozen Qwen forward collection, static/online learning, and complete costs.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Unconditionally reconcile all fourteen V793 tasks (Exp9325 through Exp9338) and preserve the authenticated V790-V792 record: V790 Exp9296 (sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8) passed reconciliation_ready_score=1; V791 Exp9297 (sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c) blocked on planner mismatch and v788 timeout while Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80) passed victris_conformal_belief_ready_score=1; V792 Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee) passed replay_authority_ready_score=1 across all 14 consumer shards and blocked solely on V792 4-vs-14 planner truncation while Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9) passed victris_td_calibration_ready_score=1 (max_tick_ms=0.7515, arena_sim_installed=false). Administrative completeness stays separate from scientific benefit; no independent generalization is claimed for the exposed human panel.

    EXISTING CODE TO READ FIRST:

    research-references.md (V793 planning scan); openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v790-preserved-20261121.md; openspec/change-proposals/research-roadmap-v790-queue-preserved-20261121.yaml; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/v790_capstone.py; python/carnot/reporting/v790_capstone_evidence.py; scripts/publication_gate.py; scripts/recurring_blocker_ledger.py; results/experiment_9311_v792_contract.json; results/experiment_9312_validation_remediation.json; results/experiment_9314_v792_victris_td_calibration_replay.json; results/experiment_9296_v790_capstone.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; research-roadmap.yaml

    TASK:

    Exp9338: Reconcile fourteen V793 outcomes and exact continuation boundaries. Deliver results/experiment_9338_v793_capstone.json. Implement scripts/experiments/experiment_9338_v793_capstone.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate both complete V793 contracts and all fourteen task outcomes in order (exp9325 through exp9338). Accept canonical primaries or explicitly identified scheduler skips; absent scientific primaries remain absent. No positive upstream gate applies to this unconditional capstone.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9338-V793 and SCENARIO-REPORT-9338-V793, extend specs first, and write failing controls before code.

    4. Preserve V789-V792 history explicitly: Exp9270 passed corpus_scan_ready_score=1 across 775,834 files; Exp9271 ran 1,226 nodes and exposed five mechanical shard defects; Exp9296 passed reconciliation_ready_score=1; Exp9300 passed victris_conformal_belief_ready_score=1; Exp9311 passed replay_authority_ready_score=1 across 14/14 shards while blocking on V792 4-vs-14 planner truncation; Exp9314 passed victris_td_calibration_ready_score=1 with arena_sim_installed=false.

    5. Account for all fourteen V793 outcomes in exact order: isolated V780-V792 roots and compact 16-shard contract parity (Exp9325), five-defect validation shard remediation (Exp9326), complete 1,226+ node validation union (Exp9327), independent Victris depth-limited CFR+ opponent-mixture search (Exp9328), frozen Qwen runtime and three shards (Exp9329-Exp9332), exact 900-answer admission (Exp9333), static five-arm energy decisions (Exp9334), six-arm continuous delayed learning with E2E-020 recovery plus Exp9225/Exp9244/SCoRE/coverage-collapse shadows (Exp9335), multi-lens decision audit with CRC feasibility and SCoRE e-value bounds (Exp9336), and complete service costs with hardware operation limits (Exp9337). Keep primary JSON compact (<10 MB) by referencing bulky historical tables via hashed sidecars.

    6. Reduce the two original static bounds, seven original learning bounds, three CES ranking bounds, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and Victris CFR+ opponent-mixture or held-out outcome from independently eligible rows only. Keep missing_file, missing_field and observed zero distinct. External absence is terminal blocked, never partial.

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

    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9338_v793_capstone.py --date {date}

    Do NOT push. Do NOT modify scripts/research_conductor.py.'
```
