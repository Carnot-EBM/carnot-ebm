# Carnot Research Roadmap v806: Repair Exp9493 _YAML_CACHE Memory-Leak & Mutation Regression, Isolate V805 Replay Roots, Four-Item Residual Validation Closure, Victris v7 Consistent-Opponent Safe-Exploitation Search, and Corrupted-Feedback/SCRC/Verify-When-Uncertain Human Energy Decisions

**Milestone:** 2026.11.806
**Created:** 2026-11-28 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.11.805, complete (pre-test wall cleared; 3 tasks executed — `Exp9493`, `Exp9496`, `Exp9506`; `Exp9494` pre-gate blocked; 10 tasks cascade-skipped).
**Execution contract:** Exactly **14 tasks, Exp9507 through Exp9520**, in the
order below, across **four phases**. The full embedded YAML contract below equals
`research-roadmap-next.yaml`, including prompts, gates, and model metadata.

The [V805 preserved queue](research-roadmap-v805-queue-preserved-20261128.yaml)
(`sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0`) and [V805 preserved design](research-roadmap-v805-preserved-20261128.md)
(`sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1`) are saved byte for byte alongside
[v805-contract-inputs.json](v805-contract-inputs.json) (`sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9`),
[v805-capstone-inputs.json](v805-capstone-inputs.json) (`sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528`),
and the preserved V790 through V804 archives. The active queue (`research-roadmap.yaml`),
conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V805 proved (and exact two-bug root cause fixed in V806)

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| Pre-test timeout wall (V794–V804 -> V805) | **CLEARED.** Smart-subset pre-tests passed in V805 (`116 passed in 244.24s`, `84 passed in 42.81s`, `89 passed in 60.27s`), ending eleven consecutive zero-execution milestones. | Does not yet establish a full-repository pytest pass. |
| `Exp9493` (`results/experiment_9493_v805_contract.json`, `sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab`) | Passed 9 of 17 consumer shards, 100% owned coverage, and exact 14-task parity. Disqualified (`contract_ready_score=0`, `replay_authority_ready_score=0`) solely on 8 historical consumer shards (`v788_contract_a`, `v788_contract_b`, `v788_capstone`, `v789`, `v790`, `v791_contract`, `v792_contract`, `v793_contract`). Direct root-cause trace in commit `5a0cda32f1` (`historical_contract_inputs.py`): (1) `_cached_safe_load` lowered `_YAML_CACHE` from `1_000_000` bytes to `100_000` bytes/`str` with no LRU cap or defensive copy, causing `Memory leak: +541..+957MB` teardown errors under `pytest_memory_watchdog.py` on all 8 shards; (2) `test_v788_contract_9255.py:651` failed `assert e.authority(root)["ready"]` in `v788_contract_b` from mutable cached YAML/root leakage. | Disqualified V805 replay authority; does not invalidate V793 `Exp9325` (16/16 shards) or V789 `Exp9270` lossless prefilter. |
| `Exp9494`–`Exp9495`, `Exp9497`–`Exp9505` | `Exp9494` refused at conductor pre-gate (`exp9493-contract.contract_ready_score==0`); `Exp9495` and `Exp9497`–`Exp9505` cascade-skipped on retired upstream (`blocked_upstream_retired`). | No frozen `unsloth/Qwen3.8-27B-GGUF` logits or human-panel energy results yet. |
| `Exp9496` (`results/experiment_9496_v805_victris_cfr_opponent_search.json`, `sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e`) | **QUALIFIED OFFLINE (`victris_cfr_search_ready_score=1`, `verdict_class=null`).** Built `subgame_cfr.py` and `opponent_mixture.py` (`v6_exp9496`) with Sequential-Equilibrium (`2601.17131`), Safe Subgame Resolving (`2611.25981`), CPC (`2603.02196`), EMFuse, Anytime-Valid-CRC, Conformal Elo, and conformity-shift auditing under `<5 ms/tick` GC-guarded CPU timing and 100% owned coverage. | `arena_sim_installed=false`, `heldout_matches_played=0`; no live opponent win-rate claim without the authenticated wheel. |
| `Exp9506` (`results/experiment_9506_v805_capstone.json`, `sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42`) | **RECONCILED (`reconciliation_ready_score=1`).** Authenticated all 14 V805 outcomes, preserved V789–V804 lineage, verified stable historical FoVer G1–G4 (`paper_ready=true`, `unmet_gates=[]`), and kept `current_science_paper_ready=false`. | Administrative reconciliation only; `GAP-ORACLE-DISTINCT` and `GAP-DETECTOR-AUROC-4208` stay open. |

## Three biggest gaps between current state and PRD

1. **FR-12: an oracle-distinct factual verifier.** Authenticated human labels (`Exp9097`),
   frozen static and online methods (`Exp9126`, `Exp9132`), lossless corpus scanning (`Exp9270`),
   and 12/13 remediated shards (`Exp9326`) exist. Repairing the two exact `Exp9493` `_YAML_CACHE`
   defects (`Exp9507`), closing the four `Exp9326` residuals (`Exp9508`), and completing the
   single-pass validation union (`Exp9509`) immediately opens the frozen `unsloth/Qwen3.8-27B-GGUF`
   energy-versus-probability benchmark (`Exp9511`–`Exp9518`).
2. **FR-06/FR-11: autonomous continuous self-learning.** Victris `v6_exp9496` is qualified offline,
   while asymptotically consistent opponent modeling under corrupted observations and online
   future-loss gain on human factual errors remain open. V806 advances both: `Exp9510` upgrades
   Victris to `v7_exp9510` with Sequence-Form Consistent Opponent Modeling (`2508.17671`),
   StratFormer Safe-Equilibrium Exploitation Blending (`2604.25796`), Corrupted-Feedback Conformal
   Filtering (`2605.20515`), and Vectorized Matrix CFR+ (`2605.14277`); `Exp9517` executes the
   frozen six-arm delayed learner (`Exp9132`) with E2E-020 hard-exit recovery plus non-interfering
   `2605.20515` corrupted-feedback and `2512.12844` Selective-CRC shadows.
3. **FR-05/FR-08/NFR-01: reproducible, affordable whole-service execution.** `Exp9507` eliminates
   the `+541..+957MB` `_YAML_CACHE` teardown regression without weakening the 500 MB memory
   watchdog, `Exp9508`–`Exp9509` complete the full validation union once, and `Exp9519` times
   complete cold/warm raw-text forward and durable adaptation services mapped to actual hardware
   operations plus `2502.15845` two-stage escalation cost accounting.

The November 7 north star remains the oracle-distinct verifier. ARC stays opportunistic and is
not scheduled in V806. Generator weights stay frozen.

## Research recorded before experiment design

The V806 scan in [research-references.md](../../research-references.md) checks all eight primary
arXiv topics and all six secondary channels on 2026-11-28 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| [Consistent Opponent Modeling in Imperfect-Information Games, `arXiv:2508.17671`](https://arxiv.org/abs/2508.17671) (Ganzfried, updated 2026) | Projected gradient descent on sequence-form strategy simplexes in `Exp9510` (`consistent_exploitation.py`), compared head-to-head against heuristic EMA tracking | `<5 ms/tick` GC-guarded CPU budget; offline qualification only when `arena_sim` is absent |
| [StratFormer: Adaptive Opponent Modeling and Exploitation, `arXiv:2604.25796`](https://arxiv.org/abs/2604.25796) (Caen, Winands & Soemers, Computers & Games 2026) | Safe-equilibrium vs. best-response exploitation blender in `Exp9510` clamped by CPC (`2603.02196`) and Safe-Subgame (`2611.25981`) certificates | Hard exploitability safety envelope; zero fabricated live arena matches |
| [Parallelizing Counterfactual Regret Minimization, `arXiv:2605.14277`](https://arxiv.org/abs/2605.14277) (Kim & Sandholm, May 2026) | Dense matrix-form CFR+ step with `<=1e-12` parity check in `Exp9510` and external hardware operation-mapping lead in `Exp9519` | CPU parity and latency measured in `Exp9510`; zero unmeasured GPU-CFR speedup claims in `Exp9519` |
| [Online Conformal Prediction with Corrupted Feedback, `arXiv:2605.20515`](https://arxiv.org/abs/2605.20515) (Wang, Zecchin & Simeone, May 2026) | Corrupted-observation conformal filter in `Exp9510` and non-interfering delayed-stream active-compensation shadow in `Exp9517` and `Exp9518` | Shadow and diagnostic only; never alters frozen `Exp9132` primary arms or `CAL50` guard |
| [Selective Conformal Risk Control (SCRC), `arXiv:2512.12844`](https://arxiv.org/abs/2512.12844) (Xu et al., v2 April 2026) | Accepted-subset selective risk shadow/slice paired with `Exp9225` deferral masks in `Exp9517` and `Exp9518` | Descriptive and shadow only; frozen primary thresholds stay unchanged |
| [Verify when Uncertain, `arXiv:2502.15845`](https://arxiv.org/abs/2502.15845) (Xue, Greenewald, Mroueh & Mirzasoleiman, updated mid-2026) | Two-stage uncertainty-triggered verifier escalation curve in `Exp9518` and amortized cost slice in `Exp9519` | Descriptive and reference only; `Exp9511`–`Exp9518` keep `generated_tokens=0` |
| [Logitext `2602.18095`](https://arxiv.org/abs/2602.18095); [CANUF `2601.12442`](https://arxiv.org/abs/2601.12442); [Neuro-Symbolic Compliance `2601.06181`](https://arxiv.org/abs/2601.06181); [NeuroSCA `2603.01272`](https://arxiv.org/abs/2603.01272); [Implicit-CoT EBM `2511.07124`](https://arxiv.org/abs/2511.07124); OpenReview 2026 *Hyper-SET* & *CEM*; `GreatDrake/jem-jax` | Deferred post-panel neuro-symbolic/EBM reference leads in `Exp9518` and JAX EBM tooling note in `Exp9519` | External leads only; no unverified extraction or hardware claims |

Secondary channel notes: checked OpenReview (*Energy-Based Transformers* ICLR 2026 Oral,
*NRGPT* ICLR 2026 Poster, *Hyper-SET*, *Recasting Transformer Layers as Energy Models*),
Semantic Scholar (`2507.02092` EBT and `2512.15605` ARM-EBM clean-room bijection audits; live
numeric citation totals not returned, prior verified counts kept frozen), Hugging Face Papers
(verification and EBT self-verification discussions), GitHub (`GreatDrake/jem-jax`,
`srigas/jaxKAN`, `stergiosba/kanx`, `VlaDexa/burn-efficient-kan`, `google/jax-md`), Extropic
(`extropic.ai/writing`: no new local hardware access beyond `Z1`/`Z1 Stick`/`Z1 Card`/`Z1T`),
and Logical Intelligence (`logicalintelligence.com`: closed commercial `Kona`/`Aleph` stack,
no public weights or local benchmark).

## Architecture

```mermaid
flowchart TD
  O["Authenticated Exp9097 and qualified Exp9126/9132/9211/9225/9244/9258/9270/9272/9286/9300/9314/9325/9496 authorities"]
  R["Bounded _YAML_CACHE repair, isolated V780-V805 roots, and 20 consumer shards under 500 MB watchdog"]
  C["Exp9507: Fix Exp9493 _YAML_CACHE leak + mutation bug, isolate V805, qualify 20 shards, bind 14 V806 tasks"]
  F["Exp9508: Close 4 exact residual Exp9326 defects and verify all disjoint shards cleanly"]
  V["Exp9509: Complete 1,226+ node V806 validation union"]
  U["Exp9510: Independent Victris v7 Consistent Opponent Modeling (2508.17671), StratFormer Safe Exploitation (2604.25796), Corrupted-Feedback OCP (2605.20515), Matrix CFR+ (2605.14277)"]
  Q["Exp9511: Frozen Qwen3.8-27B forward qualification"]
  A["Exp9512: Shard A (qids 0:100)"]
  B["Exp9513: Shard B (qids 100:200)"]
  D["Exp9514: Shard C (qids 200:300)"]
  J["Exp9515: Exact 900-answer cohort admission + Tail-CRC + GURI stats"]
  S["Exp9516: Five static calibrated binary-energy decision arms"]
  L["Exp9517: Six delayed-learning arms, E2E-020 recovery, Corrupted-Feedback OCP (2605.20515), SCRC (2512.12844), CPC, E2-LoRA, and KAN/conformal shadows"]
  E["Exp9518: Multi-lens audit + SCRC (2512.12844), Verify-When-Uncertain (2502.15845), Corrupted-Feedback OCP (2605.20515), CPC/E2-LoRA/HVD slices + Logitext/CANUF/Hyper-SET leads"]
  K["Exp9519: Complete raw-text and durable adaptation service costs + Verify-When-Uncertain/Matrix-CFR/jem-jax/Z1T/Aleph leads"]
  Z["Exp9520: Unconditional 14-outcome capstone reconciliation"]
  R --> C --> F --> V --> Q
  O --> C
  O -. "qualified Exp9270 lossless prefilter" .-> F
  O -. "qualified Exp9258-Exp9496 Victris v1-v6 stack" .-> U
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

Labels stay outside model inputs. Static fitting uses `TRAIN150`. Online fitting uses its
separate `TRAIN100` initialization. `CAL50` guards promotion. `TEST100` retention never selects
updates. All five GPU tasks run teacher-forced forwards only and generate zero tokens.

## Phase 1 — _YAML_CACHE Regression Repair, Isolated V805 Roots, Residual Validation Closure, Full Validation Union, and Victris v7 Consistent-Opponent Safe-Exploitation Search (Exp9507–Exp9510)

`Exp9507` repairs the two exact defects introduced by `Exp9493` in
`python/carnot/reporting/historical_contract_inputs.py` (restoring `_cached_safe_load` to
bytes-only `>= 1_000_000` with a strict bounded LRU cap of at most 2 entries and defensive
copying, plus explicit temporary-object cleanup so all 8 previously failing historical shards
pass with zero `Memory leak: +5xxMB` teardown errors and `test_v788_contract_9255.py:651` passes
with zero cross-test mutation leakage). It isolates generation `805` byte-for-byte, qualifies
all **20 bounded consumer shards** (`v782`–`v805`), and binds all 14 matching V806 tasks
(`exp9507`–`exp9520`).

`Exp9508` closes the four exact mechanical residuals surfaced by `Exp9326` without weakening any
assertion or memory watchdog and verifies all disjoint shards cleanly.

`Exp9509` executes the complete remediated 1,226+ node validation union once across parallel
disjoint whole-module shards (`deadline=1800`, `max_workers=2` on heavy cold-replay shards) with
compact hashed sidecars, achieving `forward_validation_ready_score=1`.

`Exp9510` has no upstream gate. Building on the qualified `v6_exp9496` Victris stack, it advances
continuous self-learning (FR-11) to `v7_exp9510` in `python/carnot/victris/consistent_exploitation.py`
with Sequence-Form Consistent Opponent Modeling (`2508.17671`), StratFormer Safe-Equilibrium
Exploitation Blending (`2604.25796`), Corrupted-Feedback Conformal Filtering (`2605.20515`),
and Vectorized Matrix CFR+ (`2605.14277`) under `<5 ms/tick` GC-guarded timing and 7-generation
Conformal Elo continuity (`v1_exp9258`..`v7_exp9510`). If `arena_sim` is absent, it qualifies
cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches).

## Phase 2 — Collect Frozen Qwen3.8-27B Logits for the Unchanged Human Panel (Exp9511–Exp9515)

`Exp9511` qualifies serial versus `chunk128` teacher-forced forwards for frozen
`unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) on GPU0 and projects all three 300-answer shard budgets.
`Exp9512`–`Exp9514` share one collector module with per-qid checkpoints across disjoint lexical
ranges (`0:100`, `100:200`, `200:300`) and hashed sidecars. `Exp9515` admits exactly the
original 900 answers and 300 qids, cold-recomputes designated raw-vector statistics, retains
upper-tail token-surprise and GURI summaries, and emits separate static (`TRAIN150`) and online
(`TRAIN100`) views plus token-entropy sequences.

## Phase 3 — Static Energy Decisions, Continuous Self-Learning, and Multi-Lens Audit (Exp9516–Exp9518)

`Exp9516` fulfills the `Energy-Based Calibrated-Decision Training Floor` by fitting the five
fixed binary Gibbs energy arms (`Exp9126`) on `TRAIN150`, calibrating temperature on `CAL50`,
and sealing all `TEST100` typed decisions before evaluator access. `Exp9517` executes the
continuous self-learning (FR-11) six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit
recovery plus non-interfering shadows, adding **Corrupted-Feedback OCP (`2605.20515`)** and
**Selective Conformal Risk Control (`2512.12844`)** alongside CPC (`2603.02196`), $E^2$-LoRA
(`2605.27482`), Tail-CRC (`2611.31065`), and prior conformal/KAN shadows. `Exp9518` audits every
eligible static and learning branch against frozen primary/secondary bounds plus descriptive
slices for **SCRC (`2512.12844`)**, **Verify when Uncertain (`2502.15845`)**, **Corrupted-Feedback
OCP (`2605.20515`)**, CPC, $E^2$-LoRA, and Hybrid Verified Decoding, and logs deferred post-panel
leads (**Logitext `2602.18095`**, **CANUF `2601.12442`**, **Neuro-Symbolic Compliance `2601.06181`**,
**NeuroSCA `2603.01272`**, **Implicit-CoT EBM `2511.07124`**, and OpenReview 2026 *Hyper-SET* / *CEM*).

## Phase 4 — Complete Service Costs, Hardware Operation Limits, and Reconciliation (Exp9519–Exp9520)

`Exp9519` times every eligible raw-text forward and durable continuous-learning service end-to-end
across three fresh processes, computes non-interfering two-stage escalation amortized cost from
**Verify when Uncertain (`2502.15845`)**, and maps measured component fractions to actual
supported hardware operations (Amdahl ceilings, local board limits, and external leads including
**Parallelizing CFR `2605.14277`**, `GreatDrake/jem-jax`, Extropic `Z1`/`Z1T`, and Logical
Intelligence `Kona 1.0`/`Aleph` with zero local FPGA/TSU/GPU-CFR speedup claims). `Exp9520`
unconditionally reconciles all 14 V806 outcomes, recomputes stable historical G1–G4 via
`scripts/publication_gate.py --json`, preserves V789–V805 history, and freezes exact continuation
boundaries.

## Inherited methods and acceptance thresholds

V806 preserves all immutable scientific methods, arms, cohorts, and acceptance thresholds from
`Exp9126`, `Exp9132`, `Exp9211`, `Exp9225`, `Exp9244`, `Exp9258`, `Exp9270`, `Exp9272`, `Exp9286`,
`Exp9300`, `Exp9314`, `Exp9325`, and `Exp9496` without weakening any bound:

- **Lossless corpus walk (`Exp9270`):** Preserve the qualified five-sentinel streaming reader.
- **Whole-answer forward statistics (`Exp9511`–`Exp9515`):** Frozen `unsloth/Qwen3.8-27B-GGUF`
  (`Q4_K_M`) via embedded `llama.cpp` tokenizer (no BOS, no chat template), literal `Question:
` /
  `
Answer:
` prefix, right caps 256/768, `chunk128`, float64 `L_i`, `NLL_i`, `H_i`, `M_i=-L_i`,
  `D_i=-z_i[a_i]+L_(i+1)`.
- **Static binary Gibbs energy (`Exp9516`):** Five arms (`prevalence`, `probability_length`,
  `raw_energy`, `combined`, `combined_donor`), `TRAIN150` scaling, ridge `0.01`, L-BFGS-B zero
  start, `CAL50` temperature in `[0.5, 1, 2, 4]`, accept `<= 0.1`, reject `>= 0.9`, else escalate.
  `energy_increment_score=1` requires both combined Brier improvement lower bounds `> 0` (10000
  paired `TEST100`-qid draws, seed `777121`, one-sided tail `0.05/2`) and no accepted-risk increase.
- **Continuous delayed self-learning (`Exp9517`):** `SHA256('v776-online'+qid)` split (`TRAIN100`
  init, ten 5-qid streams, `CAL50` guard, `TEST100` retention), fixed 57-column cubic B-spline
  basis, six primary arms, AdaGrad `lr=0.05`, L2 clip `1.0`, anchor `0.01`, `CAL50` promotion
  guard, atomic snapshots with genuine E2E-020 hard-exit recovery. `learning_signal_score=1`
  requires all five adaptive-spline future Brier lower bounds `> 0`, retained Brier upper `<= 0.005`,
  retained error upper `<= 0` (10000 paired stream draws, seed `778135`, tail `0.05/7`), and exact
  hard-exit recovery.
- **Descriptive and secondary audits (`Exp9518`):** Exact population Brier moments within `1e-12`,
  gauge shifts, secondary CES entropy reference, qualified `Exp9211`/`Exp9225`/`Exp9244` reducers,
  and all V805 + V806 non-interfering diagnostic slices and deferred post-panel reference notes.

## Complete cost and hardware requirements

`Exp9519` uses the original first 20 `TEST` qids (60 siblings), three fresh processes, seed
`776108`, probability parity `atol=1e-5 / rtol=1e-4`, and exact typed decisions. Separate cold
load, warm uncached raw-text verification, cached-feature head costs, and durable online
proposal/guard/fsync/recovery costs. Compute Amdahl ceilings `1/(1-f)` from measured
nonoverlapping fractions only.

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 20 bounded consumer shards under the unchanged 500 MB memory watchdog, residual validation closure, 1,226+ node validation union, Victris v7 consistent-opponent safe-exploitation search (`<5 ms/tick`), small-head fitting, bootstrap, conformal/KAN/audit bounds, and durable updates; stream large JSONs and write bulky tables to hashed sidecars. |
| Private disk | At least 2 GiB free for designated raw vectors, hashed sidecars, checkpoints, and logs; verify before model runs. |
| GPU0 RTX 3090 24 GB | Verify CUDA offload via `cached_current_model(gpu_index=0)` under the existing lease. Five model tasks run serially; leave GPU1 untouched. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0`. |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`); absent wheel qualifies `Exp9510` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches). |
| KV260 | Preserve qualified Ising fabric at `k_max <= 5`; dense Qwen forwards and spline updates require distinct kernels. |
| PolarFire | Preserve qualified Linux CPU dispatch only; no fabric speedup claim. |
| GateMate | Preserve unchanged physical/JTAG `0xffffffff` blocker; no repeated identical probe. |
| Wishlist / leads | Parallelizing CFR (`2605.14277`), Verify when Uncertain (`2502.15845`), `GreatDrake/jem-jax`, Hybrid Verified Decoding (`2606.01019`), Boltzmann Attention (`2606.12478`), Extropic `Z1`/`Z1 Stick`/`Z1 Card`/`Z1T`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads until access and matching bottlenecks are measured. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase
boundary, before and after minute-scale calls, and inside long loops so every silence gap stays
below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with
progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200
seconds for verification and 300 seconds for publication within the 4800-second hard cap.

`Exp9507`–`Exp9509` use Claude Opus (`max_turns=100`) for `_YAML_CACHE` leak/mutation repair,
V805 root isolation, residual validation closure, and complete validation union coordination.
Formulaic runtime, sharded forward collection, and admission (`Exp9511`–`Exp9515`) use Codex
`gpt-6.1-sol`. Scientific analysis, Victris v7 consistent-opponent safe-exploitation search,
continuous learning, complete cost, and reconciliation (`Exp9510`, `Exp9516`–`Exp9520`) use
Claude Sonnet. All five GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with
`model_load_no_generation` (2-second floor, `generated_tokens=0`); all nine CPU tasks declare
`no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9507`, `Exp9510`, and `Exp9520`
have no structured upstream gate; `Exp9512`–`Exp9514` share independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9507-contract | None; authenticate own inputs |
| exp9508-validation-closure | exp9507-contract.contract_ready_score; exp9507-contract.replay_authority_ready_score |
| exp9509-forward-qualification | exp9508-validation-closure.shard_remediation_ready_score |
| exp9510-victris-consistent-exploitation | None; authenticate own inputs |
| exp9511-logit-runtime | exp9509-forward-qualification.forward_validation_ready_score; exp9507-contract.static_methods_ready_score |
| exp9512-logits-a | exp9507-contract.source_ready_score; exp9511-logit-runtime.logit_runtime_ready_score; exp9511-logit-runtime.shard_feasible_score |
| exp9513-logits-b | exp9507-contract.source_ready_score; exp9511-logit-runtime.logit_runtime_ready_score; exp9511-logit-runtime.shard_feasible_score |
| exp9514-logits-c | exp9507-contract.source_ready_score; exp9511-logit-runtime.logit_runtime_ready_score; exp9511-logit-runtime.shard_feasible_score |
| exp9515-logit-admission | exp9512-logits-a.logits_a_ready_score; exp9513-logits-b.logits_b_ready_score; exp9514-logits-c.logits_c_ready_score |
| exp9516-static-energy | exp9515-logit-admission.admission_ready_score; exp9507-contract.static_methods_ready_score |
| exp9517-delayed-learning | exp9515-logit-admission.admission_ready_score; exp9507-contract.online_methods_ready_score |
| exp9518-decision-audit | exp9515-logit-admission.admission_ready_score |
| exp9519-complete-cost | exp9511-logit-runtime.logit_runtime_ready_score |
| exp9520-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9507 through Exp9520, in this exact order. Each path is a distinct
canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9507-contract | results/experiment_9507_v806_contract.json |
| 2 | 1 | exp9508-validation-closure | results/experiment_9508_v806_validation_closure.json |
| 3 | 1 | exp9509-forward-qualification | results/experiment_9509_v806_forward_qualification.json |
| 4 | 1 | exp9510-victris-consistent-exploitation | results/experiment_9510_v806_victris_consistent_exploitation.json |
| 5 | 2 | exp9511-logit-runtime | results/experiment_9511_v806_logit_runtime.json |
| 6 | 2 | exp9512-logits-a | results/experiment_9512_v806_logits_a.json |
| 7 | 2 | exp9513-logits-b | results/experiment_9513_v806_logits_b.json |
| 8 | 2 | exp9514-logits-c | results/experiment_9514_v806_logits_c.json |
| 9 | 2 | exp9515-logit-admission | results/experiment_9515_v806_logit_admission.json |
| 10 | 3 | exp9516-static-energy | results/experiment_9516_v806_static_energy.json |
| 11 | 3 | exp9517-delayed-learning | results/experiment_9517_v806_delayed_learning.json |
| 12 | 3 | exp9518-decision-audit | results/experiment_9518_v806_decision_audit.json |
| 13 | 4 | exp9519-complete-cost | results/experiment_9519_v806_complete_cost.json |
| 14 | 4 | exp9520-capstone | results/experiment_9520_v806_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and
`research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field
`prior_failures` compliance, operation-accurate model metadata, and all roadmap linters
(`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`,
`audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed
experiment.

## Full machine-readable contract

```yaml
milestone: 2026.11.806
milestone_title: Repair Exp9493 _YAML_CACHE Memory-Leak & Mutation Regression, Isolate V805 Replay Roots, Four-Item Residual
  Validation Closure, Victris v7 Consistent-Opponent Safe-Exploitation Search, and Corrupted-Feedback/SCRC/Verify-When-Uncertain
  Human Energy Decisions
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9507-contract
  title: 'Exp9507: Fix Exp9493 _YAML_CACHE memory-leak and mutation defects, isolate V805 roots, qualify twenty bounded consumer
    shards under the 500 MB watchdog, and bind fourteen matching V806 tasks'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9507_v806_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9493-contract; V805 cleared
    the pre-test wall and pinpointed the exact two _YAML_CACHE memory-leak (+541..+957MB) and mutable-cache defects in historical_contract_inputs.py
    (commit 5a0cda32f1); Exp9507 fixes both defects without weakening pytest_memory_watchdog.py, isolates V805 byte-for-byte,
    and qualifies all 20 bounded consumer shards.'
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}. In V793, Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9,\
    \ 8.10 MB) PASSED ALL SIX GATES: contract_ready_score=1, replay_authority_ready_score=1 across all 16 bounded consumer\
    \ shards, source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1, owned_tests, ruff, mypy, spec_coverage,\
    \ and required_checks_passed=True. Exact 14-task parity across research-roadmap-vNEXT.md and research-roadmap.yaml succeeded.\
    \ Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6, 104 KB, 2372.2s) then passed five_defect_controls=True,\
    \ 100 percent owned coverage, and 12 of the 13 original Exp9271 failing shards (862/862 nodes), disqualifying solely on\
    \ four exact mechanical residuals closed in Exp9508. V806 programmatically emits exact matching 14-task files (exp9507-exp9520)\
    \ with verified byte-for-byte embedded YAML, table, and brace-encoding parity. In V795 (2026.11.795), 0 of 14 tasks executed\
    \ (results/operational_retro_2026_11_795.json sha256:f70fa19dafe878636189dc9035b2bbc04c23115cdfbaf913c7730a4b59d04f21)\
    \ due to the same uncommitted-tree 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves V795 byte-for-byte\
    \ (openspec/change-proposals/research-roadmap-v795-queue-preserved-20261123.yaml sha256:39dfaf31f7daad4013a60846f6c3287995e0148049e523e21fd89b7275515e5d\
    \ and openspec/change-proposals/research-roadmap-v795-preserved-20261123.md sha256:54c7d179be6fd9a09be986833fa568c212506628b824d7e8ffd5068eb4715ae2)\
    \ with zero fabricated V795 primary artifacts. Earlier in V794 (2026.11.794), 0 of 14 tasks executed (results/operational_retro_2026_11_794.json):\
    \ after Exp9325's green smart-subset run took 1070.95s (294 passed, ops/.pretest-cache.json), adding test_v793_validation_remediation_9326.py\
    \ pushed the 39-file uncommitted sequential (-n 0) smart subset over the conductor's 1200s pre-test cap, causing SKIP\
    \ (Pre-tests failing, self-heal failed) on Exp9339, Exp9342, and Exp9352. V806 preserves V794 byte-for-byte (openspec/change-proposals/research-roadmap-v794-queue-preserved-20261123.yaml\
    \ sha256:4b8475b304c8a92741a2d74d7d42eceb4e0fd85826bd21201c8c7ac8e1074afa and openspec/change-proposals/research-roadmap-v794-preserved-20261123.md\
    \ sha256:a5efc135c12e939e8929904a36bb8d66b3c455962f0768ce1e70b70b20574393) with zero fabricated V794 primary artifacts.\
    \ Exp9507 isolates V793 (openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml sha256:0ac9200effebb9f6211452203cf86856ad942b75a558cf2be6e8ca29521ca5cd,\
    \ openspec/change-proposals/research-roadmap-v793-preserved-20261123.md sha256:ee5b626373ab752d0e61159e08d51221f4346563a1e1aacef4ee60974190570d,\
    \ and openspec/change-proposals/v793-contract-inputs.json sha256:051059dab44329f56c635ab711120eedf6f802999611cc4400b124c925b70ca4)\
    \ and adds direct_consumers_v793_contract (tests/python/test_v793_contract_9325.py, deadline=1800) for 17 bounded consumer\
    \ shards total. In V796 (2026.11.796), 0 of 14 tasks executed (results/operational_retro_2026_11_796.json sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85)\
    \ due to the same 36-file uncommitted sequential (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves\
    \ V796 byte-for-byte (openspec/change-proposals/research-roadmap-v796-queue-preserved-20261123.yaml sha256:ae97e021d6d6c90cdfef7a899decbd81da7c0c11ce5e9bf65a8a61b85976d77b\
    \ and openspec/change-proposals/research-roadmap-v796-preserved-20261123.md sha256:a0a28d4b2cc73f311fe2b450700c5105dcdc823d8e86f0940942eed5e7377414)\
    \ with zero fabricated V796 primary artifacts. In V797 (2026.11.797), 0 of 14 tasks executed (results/operational_retro_2026_11_797.json\
    \ sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d) due to the same 36-file uncommitted sequential\
    \ (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves V797 byte-for-byte (openspec/change-proposals/research-roadmap-v797-queue-preserved-20261124.yaml\
    \ sha256:ae21dd892a7b68178b17f17a6cd192b3fccc31170e58bd2527eee99eee8ff045 and openspec/change-proposals/research-roadmap-v797-preserved-20261124.md\
    \ sha256:c80a03711e32cd8679033781f7ae263de89a9b6a094cec8dc55943620aae6995) with zero fabricated V797 primary artifacts.\
    \ In V798 (2026.11.798), 0 of 14 tasks executed (results/operational_retro_2026_11_798.json sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4)\
    \ due to the same 36-file uncommitted sequential (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves\
    \ V798 byte-for-byte (openspec/change-proposals/research-roadmap-v798-queue-preserved-20261124.yaml sha256:0a68b9b59617484affe96f0c0657c131340e7b08389c3549de12e67cf1c95cf4\
    \ and openspec/change-proposals/research-roadmap-v798-preserved-20261124.md sha256:d83550283d326f8c89b457ed48d0e04bd4cfa6fba74423519c7c6e13d400ca41)\
    \ with zero fabricated V798 primary artifacts. In V799 (2026.11.799), 0 of 14 tasks executed (results/operational_retro_2026_11_799.json\
    \ sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199) due to the same 36-file uncommitted sequential\
    \ (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves V799 byte-for-byte (openspec/change-proposals/research-roadmap-v799-queue-preserved-20261124.yaml\
    \ sha256:5d90ad881ac3c6c3d31c973430ba46e22c28d5e29b9d4b803c09458b06e09c21 and openspec/change-proposals/research-roadmap-v799-preserved-20261124.md\
    \ sha256:9dff22932cbfdfad7ae62aa099c6e0d6d0e93edba951e18ec4c2cafdcde733dd) with zero fabricated V799 primary artifacts.\
    \ In V800 (2026.11.800), 0 of 14 tasks executed (results/operational_retro_2026_11_800.json sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5)\
    \ due to the same 36-file uncommitted sequential (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves\
    \ V800 byte-for-byte (openspec/change-proposals/research-roadmap-v800-queue-preserved-20261124.yaml sha256:df4cd2732664fc48e26cc0f021c435826a27c48f8d1b4becf7a3db86eb9aff58\
    \ and openspec/change-proposals/research-roadmap-v800-preserved-20261124.md sha256:d3451ff3c02575e062a5f5acb3fa4b25893d273939aa878dbef2b9ac5fb4787b)\
    \ with zero fabricated V800 primary artifacts. In V801 (2026.11.801), 0 of 14 tasks executed (results/operational_retro_2026_11_801.json\
    \ sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889) due to the same 36-file uncommitted sequential\
    \ (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves V801 byte-for-byte (openspec/change-proposals/research-roadmap-v801-queue-preserved-20261125.yaml\
    \ sha256:6f2761346b2ffc8086193a61216eb0a49322ba7a1155ec00b5ef85487ffd6e64 and openspec/change-proposals/research-roadmap-v801-preserved-20261125.md\
    \ sha256:52c7a1ccb2407217ee67188b9175e95f55f6a9a9ce829a9423f7b55314e26a8c) with zero fabricated V801 primary artifacts.\
    \ In V802 (2026.11.802), 0 of 14 tasks executed (results/operational_retro_2026_11_802.json sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928)\
    \ due to the same 36-file uncommitted sequential (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves\
    \ V802 byte-for-byte (openspec/change-proposals/research-roadmap-v802-queue-preserved-20261125.yaml sha256:bb11223326c096a272cbdf21d8c0be4bc8133e8c6f815ae5305b2ea4f0bc473e\
    \ and openspec/change-proposals/research-roadmap-v802-preserved-20261125.md sha256:90a7e18812dd286416543d48a55f3e6704f5a3d133c7b79535b7dbfb60e35b45)\
    \ with zero fabricated V802 primary artifacts. In V803 (2026.11.803), 0 of 14 tasks executed (results/operational_retro_2026_11_803.json\
    \ sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc) due to the same 36-file uncommitted sequential\
    \ (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves V803 byte-for-byte (openspec/change-proposals/research-roadmap-v803-queue-preserved-20261125.yaml\
    \ sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646 and openspec/change-proposals/research-roadmap-v803-preserved-20261125.md\
    \ sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32) with zero fabricated V803 primary artifacts.\
    \ In V804 (2026.11.804), 0 of 14 tasks executed (results/operational_retro_2026_11_804.json sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a)\
    \ due to the same 36-file uncommitted sequential (-n 0) 1200s smart-subset pre-test cap (HEAD ca5b54da3a). V806 preserves\
    \ V804 byte-for-byte (openspec/change-proposals/research-roadmap-v804-queue-preserved-20261126.yaml sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e\
    \ and openspec/change-proposals/research-roadmap-v804-preserved-20261126.md sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c)\
    \ with zero fabricated V804 primary artifacts. No independent generalization is claimed.\n\nEXISTING CODE TO READ FIRST:\n\
    \nresearch-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-v804-queue-preserved-20261126.yaml;\
    \ openspec/change-proposals/research-roadmap-v804-preserved-20261126.md; results/operational_retro_2026_11_804.json; openspec/change-proposals/research-roadmap-v803-queue-preserved-20261125.yaml;\
    \ openspec/change-proposals/research-roadmap-v803-preserved-20261125.md; results/operational_retro_2026_11_803.json; openspec/change-proposals/research-roadmap-v802-queue-preserved-20261125.yaml;\
    \ openspec/change-proposals/research-roadmap-v802-preserved-20261125.md; results/operational_retro_2026_11_802.json; openspec/change-proposals/research-roadmap-v801-queue-preserved-20261125.yaml;\
    \ openspec/change-proposals/research-roadmap-v801-preserved-20261125.md; results/operational_retro_2026_11_801.json; openspec/change-proposals/research-roadmap-v800-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v800-preserved-20261124.md; results/operational_retro_2026_11_800.json; openspec/change-proposals/research-roadmap-v799-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v799-preserved-20261124.md; results/operational_retro_2026_11_799.json; openspec/change-proposals/research-roadmap-v798-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v798-preserved-20261124.md; results/operational_retro_2026_11_798.json; openspec/change-proposals/research-roadmap-v797-queue-preserved-20261124.yaml;\
    \ openspec/change-proposals/research-roadmap-v797-preserved-20261124.md; results/operational_retro_2026_11_797.json; openspec/change-proposals/research-roadmap-v796-queue-preserved-20261123.yaml;\
    \ openspec/change-proposals/research-roadmap-v796-preserved-20261123.md; results/operational_retro_2026_11_796.json; openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml;\
    \ openspec/change-proposals/research-roadmap-v793-preserved-20261123.md; openspec/change-proposals/v793-contract-inputs.json;\
    \ openspec/change-proposals/research-roadmap-v792-queue-preserved-20261122.yaml; openspec/change-proposals/research-roadmap-v791-queue-preserved-20261122.yaml;\
    \ openspec/change-proposals/research-roadmap-v790-preserved-20261121.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md;\
    \ ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md;\
    \ scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;\
    \ python/carnot/reporting/protocol_owners.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v793_contract.py;\
    \ python/carnot/reporting/v793_contract_evidence.py; results/experiment_9325_v793_contract.json; results/experiment_9326_v793_validation_remediation.json;\
    \ results/experiment_9327_forward_qualification.json; results/experiment_9311_v792_contract.json; results/experiment_9314_v792_victris_td_calibration_replay.json;\
    \ results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; tests/python/test_v793_contract_9325.py;\
    \ tests/python/test_v793_validation_remediation_9326.py; research-roadmap.yaml\n\nTASK:\n\nExp9507: Isolate V793-V806\
    \ historical roots, memoize root setup for sub-1200s pre-tests, qualify seventeen consumer shards with compact sidecars,\
    \ and bind fourteen matching V806 tasks. Deliver results/experiment_9493_v806_contract.json. Implement scripts/experiments/experiment_9493_v806_contract.py,\
    \ python/carnot/reporting/v806_contract.py, and python/carnot/reporting/v806_contract_evidence.py using existing seams.\
    \ MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0,\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line at each phase boundary and before and after\
    \ every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking\
    \ calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about\
    \ 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool\
    \ call.\n\n2. PRECONDITIONS: authenticate exact inputs, immutable producer hashes and named gate operands. Check CPU,\
    \ memory, private free disk and required tools. Record missing_file, missing_field and observed zero separately in gate_check_summary.\
    \ External absence is terminal blocked, never partial. Do not repin historical evidence to mutable checkout bytes.\n\n\
    3. Before implementation use rg to inspect every caller. Confirm REQ-REPORT-9507-V806 and SCENARIO-REPORT-9507-V806 in\
    \ openspec/capabilities/research-reporting/spec.md, extend the spec first, then add failing controls before code (including\
    \ primary-JSON compactness <10 MB, owned_changed_paths coverage-list parity, disjoint split V788-contract shards, isolated\
    \ V793 historical root controls, and exact 14-task V806 parity controls).\n\n4. Authenticate V793 primaries without copying\
    \ bulky inline arrays: Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9, contract_ready_score=1,\
    \ replay_authority_ready_score=1, source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1), Exp9326\
    \ (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6, complete_disqualified_v793_validation_remediation,\
    \ shard_remediation_ready_score=0), and Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750,\
    \ blocked_gate_check_failed). Preserve V792 Exp9311 (sha256:485f96af05600a1a09f2528a0c48369b77128651781b884167e7b48e79a27cee)/Exp9314\
    \ (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9) and V789 Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831)/Exp9271\
    \ (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1) as immutable historical facts.\n\n5. Add generation\
    \ 793 to python/carnot/reporting/historical_contract_inputs.py using the preserved V793 active queue (openspec/change-proposals/research-roadmap-v793-queue-preserved-20261123.yaml\
    \ sha256:0ac9200effebb9f6211452203cf86856ad942b75a558cf2be6e8ca29521ca5cd), the preserved V793 design doc (openspec/change-proposals/research-roadmap-v793-preserved-20261123.md\
    \ sha256:ee5b626373ab752d0e61159e08d51221f4346563a1e1aacef4ee60974190570d), and openspec/change-proposals/v793-contract-inputs.json\
    \ (sha256:051059dab44329f56c635ab711120eedf6f802999611cc4400b124c925b70ca4). For suite == contract on generation 793,\
    \ omit post-run V793 deliverables (experiment_9325, experiment_9326, experiment_9327) so test_v793_contract_9325.py runs\
    \ cleanly against its exact isolated V793 authority when research-roadmap-vNEXT.md and research-roadmap.yaml advance to\
    \ V806. Update fixture root resolution in test_v793_contract_9325.py only where needed to read the isolated V793 root\
    \ without weakening any assertion. Record both the preserved V794 queue/design hashes (results/operational_retro_2026_11_794.json)\
    \ and the preserved V795 queue (sha256:39dfaf31f7daad4013a60846f6c3287995e0148049e523e21fd89b7275515e5d) and design (sha256:54c7d179be6fd9a09be986833fa568c212506628b824d7e8ffd5068eb4715ae2)\
    \ hashes alongside results/operational_retro_2026_11_795.json (sha256:f70fa19dafe878636189dc9035b2bbc04c23115cdfbaf913c7730a4b59d04f21,\
    \ experiments_completed=0) plus preserved V796 queue (sha256:ae97e021d6d6c90cdfef7a899decbd81da7c0c11ce5e9bf65a8a61b85976d77b),\
    \ design (sha256:a0a28d4b2cc73f311fe2b450700c5105dcdc823d8e86f0940942eed5e7377414), and results/operational_retro_2026_11_796.json\
    \ (sha256:15a0c1fe2720b78ea3df74594acdae5498da172ea7aa158cc0bd97c8f4ebee85, experiments_completed=0) plus preserved V797\
    \ queue (sha256:ae21dd892a7b68178b17f17a6cd192b3fccc31170e58bd2527eee99eee8ff045), design (sha256:c80a03711e32cd8679033781f7ae263de89a9b6a094cec8dc55943620aae6995),\
    \ and results/operational_retro_2026_11_797.json (sha256:b2058febc041aa96632ec4efd3c0d8dc6ca25dd44c42fecea4af5b35e4c2da7d,\
    \ experiments_completed=0) plus preserved V798 queue (sha256:0a68b9b59617484affe96f0c0657c131340e7b08389c3549de12e67cf1c95cf4),\
    \ design (sha256:d83550283d326f8c89b457ed48d0e04bd4cfa6fba74423519c7c6e13d400ca41), and results/operational_retro_2026_11_798.json\
    \ (sha256:17ac2e58e6ef33576f3a977f6c78612235e863a0e040539a1d4262cef76e9bf4, experiments_completed=0) plus preserved V799\
    \ queue (sha256:5d90ad881ac3c6c3d31c973430ba46e22c28d5e29b9d4b803c09458b06e09c21), design (sha256:9dff22932cbfdfad7ae62aa099c6e0d6d0e93edba951e18ec4c2cafdcde733dd),\
    \ and results/operational_retro_2026_11_799.json (sha256:917485b5aa40e0b161c49285b75c320eca6d35e4c6033601100579b0a11b4199,\
    \ experiments_completed=0) plus preserved V800 queue (sha256:df4cd2732664fc48e26cc0f021c435826a27c48f8d1b4becf7a3db86eb9aff58),\
    \ design (sha256:d3451ff3c02575e062a5f5acb3fa4b25893d273939aa878dbef2b9ac5fb4787b), and results/operational_retro_2026_11_800.json\
    \ (sha256:5abda74fa895d8261e9027d2720bc27e21e1fa41e78f0a870360218e80bafaf5, experiments_completed=0) plus preserved V801\
    \ queue (sha256:6f2761346b2ffc8086193a61216eb0a49322ba7a1155ec00b5ef85487ffd6e64), design (sha256:52c7a1ccb2407217ee67188b9175e95f55f6a9a9ce829a9423f7b55314e26a8c),\
    \ and results/operational_retro_2026_11_801.json (sha256:c2834d07d55b70759d79532f2239141cf63c70dc5bcf37d02c2aaf61b6980889,\
    \ experiments_completed=0) plus preserved V802 queue (sha256:bb11223326c096a272cbdf21d8c0be4bc8133e8c6f815ae5305b2ea4f0bc473e),\
    \ design (sha256:90a7e18812dd286416543d48a55f3e6704f5a3d133c7b79535b7dbfb60e35b45), and results/operational_retro_2026_11_802.json\
    \ (sha256:c6263062bb0025a30bc7e877f5d0c9049a974f5e17681791ecb7655d1514b928, experiments_completed=0) plus preserved V803\
    \ queue (sha256:445d20a4e770358f7747804ee907c04dbd513d433c6556f7dd59501eeac69646), design (sha256:996f4b71cf1eb619800afa09344c773e475945de6889944e47debc25683efd32),\
    \ and results/operational_retro_2026_11_803.json (sha256:695ecf2b17114d1a9af3d17471cd0c2e73ea4142e7762f78424dbc724f910ddc,\
    \ experiments_completed=0) plus preserved V804 queue (sha256:43282caa1578519b583bccc4de61e593450320bbf66b59d6690c99cb9cd77c5e),\
    \ design (sha256:448b7aa46df6f2e4443e2106385819ba3a168213e2233dd991a2ffb189922f1c), and results/operational_retro_2026_11_804.json\
    \ (sha256:3a384b3709842dda80dd5e0f47aee1290a474726ece4a6274438e9b1b1573b6a, experiments_completed=0) as read-only historical\
    \ lineage. Add safe read-only root memoization in historical_contract_inputs.py (preserving per-test tamper isolation\
    \ and fresh private copies on write) so repeated contract tests in the conductor smart subset stay well below the 1200s\
    \ timeout cap.\n\n6. Keep exact owned_changed_paths coverage-list parity in v806_contract.py (pass work['scope']['owned_changed_paths']\
    \ identically to legacy.lifecycle.measured) and store bulky validation_scope_manifest, validation_obligations, and historical_input_roots\
    \ tables as hashed sidecars under results/raw/experiment_9493_v806_contract/ so results/experiment_9493_v806_contract.json\
    \ stays strictly under 10 MB.\n\n7. Partition direct_consumers in v806_contract.py into seventeen bounded shards with\
    \ distinct COVERAGE_FILE (.coverage.<shard>) paths: direct_consumers_core, direct_consumers_v782, direct_consumers_v783,\
    \ direct_consumers_v784, direct_consumers_v785, direct_consumers_v786, direct_consumers_v787, direct_consumers_v788_contract_a\
    \ (deadline=1200), direct_consumers_v788_contract_b (deadline=1800), direct_consumers_v788_capstone, direct_consumers_v789,\
    \ direct_consumers_v790, direct_consumers_v791_contract (deadline=1800), direct_consumers_v791_victris (deadline=1200),\
    \ direct_consumers_v792_contract (deadline=1800), direct_consumers_v792_victris (deadline=1200), and direct_consumers_v793_contract\
    \ (tests/python/test_v793_contract_9325.py, deadline=1800). Keep verify_v788_contract_partition strict. Keep corpus_prefilter,\
    \ validation_remediation_9326, and forward_qualification tests in Exp9508/Exp9509 deferred obligation manifests.\n\n8.\
    \ Keep protocol_owners validation strict in fresh cold-replay processes for entropy_reference_protocol, label_ambiguity_protocol,\
    \ selective_deferral_protocol, and conformal_risk_protocol. Parse the fenced YAML block under Full machine-readable contract\
    \ in openspec/change-proposals/research-roadmap-vNEXT.md and compare all fourteen complete ordered V806 task objects (exp9507\
    \ through exp9520) against the active queue, accepting only conductor literal-brace encoding. Verify V793 preserved queue\
    \ and design hashes.\n\n9. Authenticate original Exp9097 human source (300 qids/900 siblings, TRAIN150/CAL50/TEST100,\
    \ shards 0:100, 100:200, 200:300), Exp9126 static five-arm protocol, Exp9132 online six-arm protocol, Exp9211 target/ambiguity,\
    \ Exp9225 selective-deferral/spline-support, Exp9244 conformal/CA-OCRC/Mycelium, Exp9258/Exp9272/Exp9286/Exp9300/Exp9314\
    \ Victris stack, and Exp9270 lossless corpus prefilter artifacts. Inventory all original 674 validation units plus affected\
    \ V780-V806 obligations in a hashed sidecar for Exp9508/Exp9509.\n\n10. Require owned tests, all seventeen partitioned\
    \ direct-consumer shards, and rejecting tamper/interleaved-replay controls to pass in fresh private processes outside\
    \ the checkout without PYTHONPATH. Set contract_ready_score=1 and replay_authority_ready_score=1 only when every shard,\
    \ 100 percent owned statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and\
    \ E2E-018/021 checks pass.\n\n11. Stop measurement by 3300 seconds using one monotonic deadline for descendants and cleanup.\
    \ Reserve 1200 seconds for final verification and 300 for publication within the 4800-second cap. Recompute every claim\
    \ from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish\
    \ through primary_publication only after actual checker receipts pass. Reconcile openspec/, _bmad/traceability.md, ops/status.md\
    \ and ops/changelog.md. Do not activate a queue, change the exclusion manifest, publish externally or modify historical\
    \ results.\n\nREQUIRED ARTIFACT FIELDS:\n- honest_verdict: complete_* for terminal outcomes; partial_* only for retryable\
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
    \ each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.\n- protocol_references:\
    \ source, evaluator labels, static, online, diagnostic, qualified Exp9211/Exp9225/Exp9244/Exp9258/Exp9270/Exp9272/Exp9286/Exp9300/Exp9314/Exp9325\
    \ authorities and three shard rosters; principle: Consumers share immutable inputs with exact names.\n- replay_authority_ready_score:\
    \ integer 0/1; principle: Seventeen split consumer shards, isolated V780-V793 roots, exact coverage file-set parity and\
    \ fresh-process cold replay must all pass.\n- contract_ready_score: integer 0/1; principle: Exact fourteen-object agreement\
    \ and passing affected checks establish administrative readiness.\n- source_ready_score: integer 0/1; principle: Original\
    \ authenticated roles and labels cannot be replaced with mutable bytes.\n- static_methods_ready_score: integer 0/1; principle:\
    \ Exp9126 five arms and both original bounds remain fixed.\n- online_methods_ready_score: integer 0/1; principle: Exp9132\
    \ six arms, recovery and seven bounds remain fixed.\n- historical_input_roots: hashed sidecar reference plus per-suite\
    \ isolated V780-V793 root summaries and V794/V795/V796/V797/V798/V799/V800/V801/V802/V803/V804 preserved lineage hashes;\
    \ principle: Successor queues cannot contaminate historical test authority or bloat primary JSON.\n- consumer_shard_rows:\
    \ shard name, test files/nodes, coverage shard path, duration_s, exit_code and passed; principle: Seventeen bounded consumer\
    \ shards with 1800s headroom on v788_contract_b and v791-v793 contract shards eliminate timeouts without dropping any\
    \ test.\n- protocol_owner_rows: protocol, owning configuration, original hash, sidecar and cold-replay outcome; principle:\
    \ Inherited replay reads its own immutable protocol authority.\n- full_task_objects: fourteen ordered complete objects;\
    \ principle: A short aspirational task list is not an execution contract.\n- validation_scope_manifest: hashed sidecar\
    \ reference plus unit counts and code/test hashes for original plus V780-V806 obligations; principle: Contract checks\
    \ grant no omitted-test credit for Exp9509.\n\nV805 EXECUTION OUTCOME AND SURGICAL EXP9507 FIX MANDATE:\n1. Pre-test wall\
    \ cleared: V805 ran 3 tasks cleanly (Exp9493, Exp9496, Exp9506; results/operational_retro_2026_11_805.json sha256:9a3ba5f0550e805ce007e0f5237c0c56850693444a283142963f9e9b5531a144).\n\
    2. Preserved V805 bytes: openspec/change-proposals/research-roadmap-v805-queue-preserved-20261128.yaml (sha256:c179b01c3ec2de7d439ad290cfb2799e9068770398cc869b016fe9444940d3a0),\
    \ openspec/change-proposals/research-roadmap-v805-preserved-20261128.md (sha256:77441db3ccf25f8942b26b3165b140489389d8b12a83ff7a82810dfa8bbfbca1),\
    \ openspec/change-proposals/v805-contract-inputs.json (sha256:ee9114435440a78cff584623dfe20ddafa4986b9ed4827abacfb2118ddcf06d9),\
    \ openspec/change-proposals/v805-capstone-inputs.json (sha256:c73e779012265293645480110aff3f0993e5342c93b17d3d4603ad41a3d40528),\
    \ results/experiment_9493_v805_contract.json (sha256:da93b8990b9e8338b3f02e95bfd1c6f2e79d780cf25b19216dbc9059742f91ab),\
    \ results/experiment_9496_v805_victris_cfr_opponent_search.json (sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e),\
    \ and results/experiment_9506_v805_capstone.json (sha256:ea5678552a306a3652c5cdaa02a3238cc673ff4ee76b3535325877cd2c9b0c42).\n\
    3. Exact two bugs to fix in python/carnot/reporting/historical_contract_inputs.py (introduced in commit 5a0cda32f1) WITHOUT\
    \ weakening pytest_memory_watchdog.py (500 MB) or any existing test assertion:\n   (a) Restore _cached_safe_load to bytes-only\
    \ >= 1_000_000 bytes with a strict bounded LRU cap (at most 2 entries) AND return copy.deepcopy() (or never cache mutable\
    \ parsed trees across mutations), and explicitly release temporary large dicts + gc.collect() inside root setup so ALL\
    \ 8 previously failing shards (v788_contract_a, v788_contract_b, v788_capstone, v789, v790, v791_contract, v792_contract,\
    \ v793_contract) finish with ZERO 'Memory leak: +5xxMB' teardown errors.\n   (b) Confirm test_v788_contract_9255.py::test_complete_object_mutations_and_collisions\
    \ (line 651 assert e.authority(root)['ready']) passes cleanly inside v788_contract_b with zero cross-test YAML or root-cache\
    \ mutation leakage.\n   (c) Isolate generation 805 in historical_contract_inputs.py (CAPSTONES/PRESERVED_LINEAGE and original_root)\
    \ and add bounded V805 consumer shards (direct_consumers_v805_contract, direct_consumers_v805_victris, direct_consumers_v805_capstone\
    \ — 20 bounded consumer shards total, each with deadline=1800 where needed).\n   (d) Record flushed progress lines at\
    \ every phase boundary, before/after every shard subprocess, and write any new/edited file over 200 lines in <=200-line\
    \ chunks with a progress line between chunks.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9493_v806_contract.py --date {date}\n\nDo NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9508-validation-closure
  title: 'Exp9494: Close the four exact residual Exp9326 validation defects without weakening any assertion'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9508_v806_validation_closure.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9507-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9507-contract
    artifact_field: replay_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9494-validation-closure;
    V805 pre-gate refusal was caused solely by Exp9493''s _YAML_CACHE memory-leak/mutation regression which Exp9507 repairs
    first.'
  prompt: 'CONTEXT:


    Work in {project_root} on {date}. In V793, Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)
    passed contract_ready_score=1 and replay_authority_ready_score=1 across all 16 consumer shards. Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6,
    104 KB, 2372.2s) then passed upstream_preconditions=True, five_defect_controls=True, 100.0 percent owned statement coverage,
    and 12 of the 13 original Exp9271 failing shards (e2e018_021 25/25, historical_module_0..4 36/36, shard_consumers_v789
    22/22, shard_original_reporting_and_v779 177/177, shard_v780_controls 84/84, shard_v781_v782_causal_and_lint 48/48, shard_original_adversarial_a
    245/245, shard_v781_v782_arc_and_regressions 225/225 = 862/862 nodes passing). Forensic inspection of Exp9326 sidecars
    reduced its disqualification to FOUR EXACT RESIDUAL DEFECTS: (A) exp9270_corpus_prefilter_parity passed 24/25 tests and
    errored at teardown of tests/python/test_v788_corpus_prefilter_9256.py::test_req_9256_gate_operands_and_historical_receipts
    with Memory leak: +519MB; (B) historical_successor_v790, historical_successor_v791, and historical_successor_v792 passed
    12/13/16 tests with zero failures before hitting KeyboardInterrupt at ~940s against deadline=1050 under parallel contention;
    (C) shard_consumers_v784 (23 passed, 1 failed) failed tests/python/test_v784_capstone_9221.py::test_private_real_cli only
    because test_suite_mutation_check saw in-flight edits to python/carnot/reporting/count_validator_8567.py during the run;
    and (D) owned_validation_and_coverage missed 21 lines in modified_statement_coverage (primary_publication.py:19, v789_forward_qualification.py:472,474,475,483,503,
    historical_contract_inputs.py:198,211,500,568-589,872) and invoked an unrequested 85,913-test full_python_suite with deadline=1200
    (rc=-9 at 4 percent). Exp9508 closes all four residuals cleanly without weakening any assertion or memory watchdog and
    verifies every shard passes before Exp9509 runs the complete validation union.


    EXISTING CODE TO READ FIRST:


    research-references.md (V806 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v788_corpus_prefilter.py;
    python/carnot/reporting/v789_forward_qualification.py; python/carnot/reporting/v793_validation_remediation.py; python/carnot/reporting/count_validator_8567.py;
    tests/python/test_v788_corpus_prefilter_9256.py; tests/python/test_v789_corpus_prefilter_9270.py; tests/python/test_v784_capstone_9221.py;
    tests/python/test_v790_contract_9283.py; tests/python/test_v791_contract_9297.py; tests/python/test_v792_contract_9311.py;
    tests/python/test_v793_contract_9325.py; tests/python/test_v793_validation_remediation_9326.py; results/experiment_9325_v793_contract.json;
    results/experiment_9326_v793_validation_remediation.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json


    TASK:


    Exp9508: Close the four exact residual Exp9326 validation defects without weakening any assertion. Deliver results/experiment_9494_v806_validation_closure.json.
    Implement scripts/experiments/experiment_9494_v806_validation_closure.py, python/carnot/reporting/v806_validation_closure.py,
    and targeted module fixes. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or
    generation; current_llm_invocations=0, generated_tokens=0.


    CONCRETE STEPS:


    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.


    2. PRECONDITIONS: authenticate Exp9507 (contract_ready_score==1 and replay_authority_ready_score==1), Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6),
    Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831, corpus_scan_ready_score==1), and Exp9271
    (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1). Check CPU, memory, git history access, and
    private free disk. Missing external inputs write terminal blocked with gate_check_summary.


    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9508-V806 and SCENARIO-REPORT-9508-V806 in openspec/capabilities/research-reporting/spec.md,
    extend the spec first, then write failing reproduction controls for all four residual Exp9326 defect buckets before editing
    production code.


    4. Fix Residual Defect A (exp9270_corpus_prefilter_parity +519MB teardown memory leak): inspect python/carnot/reporting/v788_corpus_prefilter.py
    and tests/python/test_v788_corpus_prefilter_9256.py::test_req_9256_gate_operands_and_historical_receipts to identify why
    authenticate_only=True retains >500 MB across teardown (streaming large historical JSON reads, avoiding retained full-document
    copies, or clearing temporary caches without weakening the memory watchdog or any test assertion). Verify tests/python/test_v788_corpus_prefilter_9256.py
    and tests/python/test_v789_corpus_prefilter_9270.py pass 100 percent under the unchanged memory watchdog.


    5. Fix Residual Defect B (historical_successor_v790/v791/v792 KeyboardInterrupt at ~940s): in python/carnot/reporting/v806_validation_closure.py
    schedule heavy cold-replay successor shards (historical_successor_v790, historical_successor_v791, historical_successor_v792,
    historical_successor_v793) with explicit per-shard deadline=1800 and bounded concurrency max_workers=2 (instead of saturating
    CPU against a shared 1050s cap), and verify all four successor shards pass with zero failures, errors, missing, or censored
    nodes.


    6. Fix Residual Defect C (shard_consumers_v784 clean-checkout execution): complete all source and test edits before launching
    shard measurement so no repository file is modified while test_v784_capstone_9221.py::test_private_real_cli runs its test_suite_mutation_check,
    and verify all 24/24 nodes in shard_consumers_v784 pass cleanly.


    7. Fix Residual Defect D (modified_statement_coverage 100 percent + scoped validation receipts): add real unit controls
    covering all 21 previously-uncovered statements in primary_publication.py (line 19), v789_forward_qualification.py (lines
    472, 474, 475, 483, 503), and historical_contract_inputs.py (lines 198, 211, 500, 568, 572-576, 579-580, 585-586, 589,
    872) plus any newly modified statements so both owned_statement_coverage and modified_statement_coverage reach 100.0 percent
    with zero exclusions. Remove the unrequested 85,913-test full_python_suite subprocess from Exp9508 validation_receipts
    (full disjoint obligation execution belongs to Exp9509).


    8. Re-verify all 13 previously-failing Exp9271 shards, all 4 historical successor shards (v790-v793), and exp9270_corpus_prefilter_parity
    in fresh private subprocesses with distinct .coverage.<shard> files and 0 failures/errors/missing/censored nodes. Keep
    primary JSON strictly under 10 MB using hashed sidecars under results/raw/experiment_9494_v806_validation_closure/.


    9. Set shard_remediation_ready_score=1 only when all four residual defect controls, all 18 shards (13 Exp9271 + 4 historical
    successor + exp9270 parity), 100 percent owned and modified statement coverage with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks pass.


    10. Stop measurement by 3300 seconds using one monotonic deadline; reserve 1200 seconds for verification and 300 for publication
    within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py
    --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md
    and ops/changelog.md. Do not activate a queue, edit the exclusion manifest or publish externally.


    REQUIRED ARTIFACT FIELDS:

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

    - shard_remediation_ready_score: integer 0/1; principle: All four residual Exp9326 defects, all 18 verification shards,
    and 100 percent owned and modified coverage must pass without weakening any assertion.

    - defect_remediation_rows: defect_id, target_shards, root_cause, fix_files, before_failures, after_failures, passed; principle:
    Every closed residual defect must map one-to-one to a verified root cause and passing re-check.

    - remediated_shard_rows: shard_name, module_count, completed, failed, missing, censored, duration_s, exit_code, passed;
    principle: Every verification shard must pass cleanly with zero censored nodes before Exp9509 runs the full union.


    V806 note: include tests/python/test_v805_contract_9493.py, tests/python/test_victris_cfr_opponent_search_9496.py, and
    tests/python/test_v805_capstone_9506.py cleanly in the disjoint shard inventory with deadline=1800 and max_workers=2 on
    heavy cold-replay shards, emitting flushed progress lines before/after every shard and writing any file over 200 lines
    in <=200-line chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9494_v806_validation_closure.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9509-forward-qualification
  title: 'Exp9495: Execute the complete remediated V805 validation union once across disjoint shards'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9509_v806_forward_qualification.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9508-validation-closure
    artifact_field: shard_remediation_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9495-forward-qualification;
    unblocked once Exp9507 repairs the _YAML_CACHE regression and Exp9508 closes all four Exp9326 residuals.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. In V793, Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)
    passed contract_ready_score=1 and replay_authority_ready_score=1 across 16/16 shards, Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6)
    passed 12/13 original Exp9271 shards, and Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750)
    skipped at its gate. Exp9507 now isolates V793 across 17 bounded consumer shards, and Exp9508 has closed all four residual
    Exp9326 defects with 18/18 shards passing. Exp9509 executes the complete original 621 plus 53 V779 nodes and every affected
    V780-V806 obligation (including Exp9270 lossless corpus traversal, Exp9272/Exp9286/Exp9300/Exp9314 Victris modules, Exp9507
    contract, and Exp9508 remediation controls) once under the current revision in parallel disjoint whole-module shards before
    any frozen Qwen3.8-27B forward task runs.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/v789_forward_qualification.py;
    python/carnot/reporting/forward_qualification_9140.py; python/carnot/reporting/receipt_qualification_9125.py; tests/python/test_v789_forward_qualification_9271.py;
    results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; results/experiment_9311_v792_contract.json;
    results/experiment_9314_v792_victris_td_calibration_replay.json; results/experiment_9325_v793_contract.json; results/experiment_9326_v793_validation_remediation.json

    TASK:

    Exp9509: Execute the complete remediated V806 validation union once across disjoint shards. Deliver results/experiment_9495_v806_forward_qualification.json.
    Implement scripts/experiments/experiment_9495_v806_forward_qualification.py reusing v789_forward_qualification.py seams.
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9508 shard_remediation_ready_score==1,
    Exp9507 contract_ready_score==1, Exp9270 corpus_scan_ready_score==1) before dependent work. Check imports, CPU/memory
    limits and private free disk. Distinguish missing_file, missing_field and observed zero. Missing external inputs produce
    terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9509-V806 and SCENARIO-REPORT-9509-V806. Extend specs
    first, then write failing controls before code. Freeze units, exclusions, formulas and the complete obligation union before
    outcomes.

    4. Freeze the complete union of all 621 original nodes, 53 V779 additions, and all affected V780-V806 obligations (explicitly
    including test_causal_validation_9181.py, isolated V780-V793 contract/capstone suites, Exp9211, Exp9225, Exp9244, Exp9258,
    Exp9270, Exp9272, Exp9286, Exp9300, Exp9314, Exp9325, Exp9326, Exp9507, Exp9508, and Exp9509 controls, using per-shard
    deadline=1800 and bounded max_workers=2 for heavy cold-replay contract shards). Store large per-node lists in a hashed
    sidecar under results/raw/experiment_9495_v806_forward_qualification/ so primary JSON stays strictly under 10 MB. Past
    completions grant zero current execution credit; no retired task ID is a dependency.

    5. Execute the complete normal orchestration once under the current code revision across balanced parallel disjoint whole-module
    shards with distinct COVERAGE_FILE (.coverage.<shard>) paths, ensuring shard_v781_v782_arc_and_regressions includes python/carnot/agentic/arc_solver_kit.py
    in its coverage scope and e2e018_021 runs cleanly with zero missing nodes. Preserve whole-module fixture lifetimes and
    measured setup/call/teardown clocks. Count each obligation once in this invocation and consume same-invocation authenticated
    receipts in final verification rather than running the suite twice.

    6. Emit forward_validation_ready_score=1 only when the entire node and command union (0 failed, 0 missing, 0 duplicate,
    0 censored), exact code/config revision, 100 percent owned statement coverage with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks pass within budget. Any missing, failed
    or censored obligation leaves forward_validation_ready_score=0.

    7. Stop measurement by 3300 seconds using one monotonic deadline for all descendants; reserve 1200 seconds for verification
    and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py
    --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md
    and ops/changelog.md. Preserve historical primaries, quarantines and exclusions. Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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

    - forward_validation_ready_score: integer 0/1; principle: Only complete normal-path execution authorizes current model
    evidence.

    - node_completion_rows: per-shard summary rows plus hashed sidecar reference for all original and added node IDs, phase
    exits and actual durations; principle: No duplicated or absent node can satisfy the full union.

    - qualified_revision_reference: exact code and configuration plus full validation receipts; principle: Downstream work
    uses only the revision actually tested.


    V806 note: run every disjoint whole-module shard once with flushed progress lines before/after each shard and <=200-line
    chunked writes for any file over 200 lines.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9495_v806_forward_qualification.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9510-victris-consistent-exploitation
  title: 'Exp9510: Advance Victris to v7 with Sequence-Form Consistent Opponent Modeling (2508.17671), StratFormer Safe-Equilibrium
    Exploitation Blending (2604.25796), Corrupted-Feedback Conformal Filtering (2605.20515), and Vectorized Matrix CFR+ (2605.14277)'
  phase: 1
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 50
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9510_v806_victris_consistent_exploitation.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  prompt: 'CONTEXT:


    Work in {project_root} on {date}. This task advances the continuous self-learning (FR-11), Victris Arena Self-Improvement
    Floor, and Energy-Based Calibrated-Decision Training Floor independently of the human-panel validation chain.

    In V805, Exp9496 (results/experiment_9496_v805_victris_cfr_opponent_search.json, sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e)
    SUCCEEDED with victris_cfr_search_ready_score=1, honest_verdict=complete_null_victris_cfr_search_qualified_no_arena_sim,
    verdict_class=null, 100 percent owned statement coverage, and sub-5ms GC-guarded latency across all six archive generations
    (v1_exp9258 through v6_exp9496). It built python/carnot/victris/subgame_cfr.py and python/carnot/victris/opponent_mixture.py
    with Sequential-Equilibrium (2601.17131), Safe Subgame Resolving (2611.25981), CPC (2603.02196), EMFuse, Anytime-Valid-CRC
    (2602.04364), Conformal Elo (2606.13221), and conformity-shift auditing (2609.04445).

    In V806, Exp9510 builds the seventh generation (v7_exp9510) without breaking any existing v1..v6 Victris module or test.
    Zero LLM calls (no_model_load, MODEL_SPECS=[]). If arena_sim is absent, qualify cleanly offline (verdict_class=null, arena_sim_installed=false,
    heldout_matches_played=0, zero fabricated live matches).


    EXISTING CODE TO READ FIRST:


    research-references.md (V806 planning scan); python/carnot/victris/subgame_cfr.py; python/carnot/victris/opponent_mixture.py;
    python/carnot/victris/td_calibration.py; python/carnot/victris/conformal_policy.py; python/carnot/victris/belief_tracker.py;
    python/carnot/victris/replay_auditor.py; results/experiment_9496_v805_victris_cfr_opponent_search.json; tests/python/test_victris_cfr_opponent_search_9496.py;
    openspec/capabilities/research-reporting/spec.md.


    TASK:


    Implement python/carnot/victris/consistent_exploitation.py (advancing the Victris stack to v7_exp9510) integrating four
    V806 arXiv methods strictly inside the <5 ms/tick GC-guarded deterministic CPU budget:

    1. Sequence-Form Consistent Opponent Modeling (arXiv:2508.17671, Ganzfried 2026): projected gradient descent on compact
    sequence-form strategy simplexes with Bayesian Dirichlet prior regularization, benchmarked head-to-head against a heuristic
    frequency/EMA opponent tracker across deterministic non-stationary opponent regimes (measuring asymptotic L1 strategy-estimation
    error and convergence gap).

    2. StratFormer Safe-Equilibrium vs. Best-Response Exploitation Blending (arXiv:2604.25796, Caen, Winands & Soemers 2026):
    adaptive blending weight lambda_t in [0, 1] interpolating between subgame_cfr.py safe-subgame CFR+ policy and consistent-opponent
    best response, hard-clamped by CPC (2603.02196) likelihood-ratio bounds and Safe-Subgame (2611.25981) safety certificates
    so post-hoc exploitability stays within the certified safety envelope.

    3. Corrupted-Feedback Conformal Filter & Active Compensation (arXiv:2605.20515, Wang, Zecchin & Simeone 2026): residual-filtering
    and active-compensation online conformal guard protecting fog-of-war belief updates and risk calibration under deterministic
    injected observation-corruption rates (0 percent, 10 percent, 25 percent).

    4. Vectorized Matrix-Form CFR+ Inner Step (arXiv:2605.14277, Kim & Sandholm 2026): dense NumPy matrix-form CFR+ update
    benchmarked against scalar-loop CFR+ from subgame_cfr.py, asserting <=1e-12 policy parity and measuring CPU speedup and
    per-tick max latency strictly below 5.0 ms (GC-guarded via time.thread_time_ns()).

    5. Seven-generation archive continuity audit (v1_exp9258 through v7_exp9510) preserving Bradley-Terry + Conformal Elo
    (2606.13221) and conformity-shift auditing (2609.04445), plus honest arena_sim wheel check.


    CONCRETE STEPS:


    1. Emit flushed progress lines (`print(..., flush=True)`) at every phase boundary, before and after every benchmark/test/subprocess
    call, and every 50 ticks/rounds inside long loops so no silence gap ever exceeds 600s.

    2. Write any new or edited file exceeding 200 lines in multiple tool calls of at most 200 lines each, emitting a short
    progress message between file chunks.

    3. Update openspec/capabilities/research-reporting/spec.md first with REQ-VICTRIS-9510-* and SCENARIO-VICTRIS-9510-* requirements
    (spec-first workflow).

    4. Implement python/carnot/victris/consistent_exploitation.py with clean typed interfaces, GC-guarded per-tick thread_time_ns()
    windows, and deterministic seeding.

    5. Implement scripts/experiments/experiment_9510_v806_victris_consistent_exploitation.py and comprehensive unit/CLI tests
    in tests/python/test_victris_consistent_exploitation_9510.py tracing every test to REQ-VICTRIS-9510-* / SCENARIO-VICTRIS-9510-*,
    achieving 100 percent statement coverage on python/carnot/victris/consistent_exploitation.py with zero exclusions.

    6. Run the experiment script to produce results/experiment_9510_v806_victris_consistent_exploitation.json, then run pytest
    (including tests/python/test_victris_cfr_opponent_search_9496.py and tests/python/test_victris_consistent_exploitation_9510.py),
    ruff check/format, mypy strict, scripts/check_spec_coverage.py on touched tests, scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py
    --strict on the artifact.


    REQUIRED ARTIFACT FIELDS:


    - experiment_id, milestone (2026.11.806), task_id (exp9510-victris-consistent-exploitation), run_date, duration_s, random_seed,
    reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_deterministic_simulation), inference_substrate_class
    (no_model_load), generated_tokens (0), verifier_is_oracle (false).

    - honest_verdict: complete_null_victris_v7_consistent_exploitation_qualified_no_arena_sim (when arena_sim absent) or complete_positive_victris_v7_consistent_exploitation_arena_sim
    (only if authenticated arena_sim wheel runs live matches).

    - verdict_class: closed enum (null when arena_sim absent; positive only on live authenticated arena_sim win).

    - victris_v7_ready_score: integer 0/1 (1 iff all 4 V806 mechanisms pass parity, safety, corrupted-feedback coverage, <5
    ms/tick GC-guarded latency, and 100 percent owned coverage).

    - arena_sim_installed (bool), heldout_matches_played (int, 0 if wheel absent).

    - per_unit_rows / rows: per-regime comparison rows (regime_id, opponent_type, corruption_rate, consistent_pgd_l1_error,
    heuristic_ema_l1_error, l1_error_reduction, blend_lambda_mean, cpc_clamp_rate, safety_certificate_passed, corrupted_ocp_coverage,
    uncompensated_ocp_coverage, matrix_cfr_max_diff, matrix_cfr_speedup, max_tick_ms, within_5ms_target).

    - archive_versions: 7-generation continuity list (v1_exp9258 through v7_exp9510) with theta_sha256, median_tick_ms, max_tick_ms,
    and Conformal Elo intervals.

    - owned_statement_coverage, required_checks_passed, gate_check_summary.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9510_v806_victris_consistent_exploitation.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
  operator_override: '2026-05-29 operator directive (standing): forward v7_exp9510 advance on top of qualified Exp9496 (victris_cfr_search_ready_score=1,
    v6_exp9496, sha256:e1132e0edfe4a31d40a74ca8bb79aadfd344210bdcf24d21f2e5e865f03a6e2e); adds four new V806 arXiv mechanisms
    (2508.17671, 2604.25796, 2605.20515, 2605.14277) under <5 ms/tick GC-guarded CPU timing.'
- id: exp9511-logit-runtime
  title: 'Exp9497: Qualify frozen Qwen forwards and all three shard budgets'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9511_v806_logit_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9509-forward-qualification
    artifact_field: forward_validation_ready_score
    op: ==
    value: 1
  - upstream: exp9507-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9497-logit-runtime; V805
    cascade-skipped after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py
    or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Exp9301 skipped in V791 and V792 did not reach Phase 2 due to planner truncation despite
    Exp9311 passing replay_authority_ready_score=1 (14/14 shards). After Exp9507-Exp9509 qualify matching 14-task parity,
    isolated V780-V806 roots, five remediated shard defects, and the complete validation union, Exp9511 qualifies frozen unsloth/Qwen3.8-27B-GGUF
    teacher-forced forwards on GPU0 and projects all three 100-qid shard budgets. The original human panel remains exposed
    development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml;
    openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py;
    python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/embedding_runtime_9098.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9098_v776_embedding_runtime.json;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9511: Qualify frozen Qwen forwards and all three shard budgets. Deliver results/experiment_9497_v806_logit_runtime.json.
    Implement scripts/experiments/experiment_9497_v806_logit_runtime.py using existing library seams. MODEL_SPECS: [{{"hf_id":
    "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation.
    Use frozen Qwen teacher-forced forwards only; generated_tokens=0. model_load_no_generation has a 2-second floor; do not
    add token generation or duration padding.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9509 forward_validation_ready_score==1
    and Exp9507 static_methods_ready_score==1). Check imports, CPU/memory limits and private free disk (>=2 GiB). Resolve
    cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M; verify GGUF embedded tokenizer via llama.cpp (never
    AutoTokenizer), GPU0 lease, free VRAM and llama_supports_gpu_offload()==True. Pin GGUF and llama.cpp build hashes. Leave
    GPU1 untouched. Any missing resource writes terminal blocked_no_run with gate_check_summary; no download or small-model
    fallback.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9511-V806 and SCENARIO-REPORT-9511-V806, extend specs
    first, and write failing controls before code.

    4. Bind the frozen Exp9126 tokenization, Question/Answer prefix bytes, caps 256/768, full vocabulary and chunk128 protocol.
    Freeze a six-text pilot selected by text-length quantiles from the label-blind roster before model access.

    5. Verify serial versus chunk128 logit parity within atol 1e-5 / rtol 1e-4, identical token IDs, exact first-answer alignment,
    context reset, one-token answers, adjacent chunk boundaries and nonfinite-output refusal.

    6. Measure load, forward, float64 reduction, serialization, checkpoint and memory/disk costs. Project each of the three
    300-answer shards from its capped token lengths and worst observed per-token rate plus load/checkpoint overhead. Require
    each full shard projection <= 3300 seconds and free disk >= 2 GiB plus measured storage. Emit logit_runtime_ready_score
    and shard_feasible_score separately; generated_tokens remains 0.

    7. Run owned unit and real child-process coverage with 100 percent owned statements and zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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


    V806 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9497_v806_logit_runtime.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9512-logits-a
  title: 'Exp9498: Collect complete frozen Qwen logit shard A'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9512_v806_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9507-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9511-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9511-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9498-logits-a; V805 cascade-skipped
    after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard A skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9507-Exp9511 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9512
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 0:100 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9512: Collect complete frozen Qwen logit shard A. Deliver results/experiment_9498_v806_logits_a.json. Implement scripts/experiments/experiment_9498_v806_logits_a.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9507 source_ready_score==1, Exp9511 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9512-V806 and SCENARIO-REPORT-9512-V806, extend specs
    first, and write failing controls before code.

    4. Authenticate shard A from Exp9507: lexical qid indices 0:100, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Retain
    designated raw full-vocabulary vectors for the global first 20 lexical qids, all siblings, first 8 answer positions. Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9498_v806_logits_a/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_a_ready_score=1. Share one collector module across Exp9512,
    Exp9513 and Exp9514.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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


    V806 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9498_v806_logits_a.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9513-logits-b
  title: 'Exp9499: Collect complete frozen Qwen logit shard B'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9513_v806_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9507-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9511-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9511-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9499-logits-b; V805 cascade-skipped
    after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard B skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9507-Exp9511 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9513
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 100:200 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9513: Collect complete frozen Qwen logit shard B. Deliver results/experiment_9499_v806_logits_b.json. Implement scripts/experiments/experiment_9499_v806_logits_b.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9507 source_ready_score==1, Exp9511 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9513-V806 and SCENARIO-REPORT-9513-V806, extend specs
    first, and write failing controls before code.

    4. Authenticate shard B from Exp9507: lexical qid indices 100:200, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9499_v806_logits_b/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_b_ready_score=1. Reuse the shared collector module from
    Exp9512.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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


    V806 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9499_v806_logits_b.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9514-logits-c
  title: 'Exp9500: Collect complete frozen Qwen logit shard C'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9514_v806_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9507-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9511-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9511-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9500-logits-c; V805 cascade-skipped
    after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Shard C skipped in V789 after Exp9271 failed on five mechanical shard defects. After
    Exp9507-Exp9511 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9514
    collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 200:300 (100 qids, 300 answers).
    The human panel remains exposed development; no independent generalization is claimed.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py;
    results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9514: Collect complete frozen Qwen logit shard C. Deliver results/experiment_9500_v806_logits_c.json. Implement scripts/experiments/experiment_9500_v806_logits_c.py
    using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested
    inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9507 source_ready_score==1, Exp9511 logit_runtime_ready_score==1
    and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0
    lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources
    write terminal blocked_no_run with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9514-V806 and SCENARIO-REPORT-9514-V806, extend specs
    first, and write failing controls before code.

    4. Authenticate shard C from Exp9507: lexical qid indices 200:300, 100 qids and all three siblings (300 answers). Preserve
    original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator
    tags and annotation metadata as model features.

    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix
    bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep
    per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9500_v806_logits_c/.

    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished
    units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve
    cross-chunk adjacent pairs and reset context between answers.

    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty
    forwards, exact model custody and all required fields for logits_c_ready_score=1. Reuse the shared collector module from
    Exp9512.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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


    V806 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9500_v806_logits_c.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9515-logit-admission
  title: 'Exp9501: Admit the exact full cohort and retain separate fit views'
  phase: 2
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9515_v806_logit_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9512-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9513-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9514-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9501-logit-admission;
    V805 cascade-skipped after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py
    or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Logit admission skipped in V789 after Exp9271 failed on five mechanical shard defects.
    After Exp9512-Exp9514 collect all three 100-qid shards, Exp9515 joins the exact 900-answer / 300-qid human cohort, verifies
    raw-vector recomputation, and emits separate static and online feature views without model calls.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; results/experiment_9126_v778_logit_methods.json;
    results/experiment_9132_v778_online_methods.json

    TASK:

    Exp9515: Admit the exact full cohort and retain separate fit views. Deliver results/experiment_9501_v806_logit_admission.json.
    Implement scripts/experiments/experiment_9501_v806_logit_admission.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9512 logits_a_ready_score==1, Exp9513
    logits_b_ready_score==1, Exp9514 logits_c_ready_score==1). Distinguish missing_file, missing_field and observed zero.
    Missing external inputs produce terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9515-V806 and SCENARIO-REPORT-9515-V806, extend specs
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


    V806 addition (non-interfering metadata): retain per-answer upper-tail token-surprise summaries from the teacher-forced
    NLL_i sequences alongside CES token-entropy sequences and GURI top-candidate token-identity summaries so Exp9517 and Exp9518
    can audit Tail-CRC (arXiv:2611.31065) without modifying frozen Exp9126 or Exp9132 primary features.


    V806 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9501_v806_logit_admission.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9516-static-energy
  title: 'Exp9502: Train the five fixed human energy decision arms'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 60
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9516_v806_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9515-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9507-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9502-static-energy; V805
    cascade-skipped after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py
    or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Static calibrated-decision energy training (CLAUDE.md Energy-Based Calibrated-Decision
    Training Floor) skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9515 admits the exact 900-answer
    feature views, Exp9516 fits the five frozen binary Gibbs energy arms from Exp9126 on TRAIN150, calibrates temperature
    on CAL50, and seals all TEST100 typed decisions (accept/reject/escalate) before evaluator access.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9126_v778_logit_methods.json

    TASK:

    Exp9516: Train the five fixed human energy decision arms. Deliver results/experiment_9502_v806_static_energy.json. Implement
    scripts/experiments/experiment_9502_v806_static_energy.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class:
    no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9515 admission_ready_score==1 and Exp9507
    static_methods_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce
    terminal blocked evidence with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9516-V806 and SCENARIO-REPORT-9516-V806, extend specs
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
    convergence and provenance only; retain fitted parameters and transforms for Exp9519 service replay.

    7. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.

    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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


    V806 execution discipline: emit flushed progress lines at every phase boundary, before/after minute-scale calls, and inside
    loops, and write any file over 200 lines in <=200-line chunks with a progress message between chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9502_v806_static_energy.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9517-delayed-learning
  title: 'Exp9517: Measure continuous small-energy learning with recovery, Corrupted-Feedback OCP (2605.20515), Selective-CRC
    (2512.12844), CPC (2603.02196), E2-LoRA (2605.27482), Tail-CRC, KAN-Sobolev, Anytime-Valid-CRC, OLCP-Hedge, ExAUL, MACI,
    and CA-OCRC shadows'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9517_v806_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9515-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9507-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9503-delayed-learning;
    V805 cascade-skipped after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py
    or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Continuous self-learning (FR-11) skipped in V789 after Exp9271 failed on five mechanical
    shard defects. Both Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693)
    are qualified. Once Exp9515 admits the exact 900-answer online feature view, Exp9517 executes the unchanged six frozen
    delayed-learning arms from Exp9132 with genuine E2E-020 hard-exit recovery, plus non-interfering Exp9225 selective-deferral,
    Exp9244 CA-OCRC capacity-constrained, arXiv:2610.10829 partial-verification label-cost, and arXiv:2611.23427 stability-versus-plasticity
    shadow streams.

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/online_methods_runner_9132.py; python/carnot/memory/human_online_9099.py;
    python/carnot/reporting/conformal_risk_9244.py; tests/python/test_hard_exit_learning_qualification_8206.py; results/experiment_9132_v778_online_methods.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9517: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and
    stability-plasticity shadows. Deliver results/experiment_9503_v806_delayed_learning.json. Implement scripts/experiments/experiment_9503_v806_delayed_learning.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9515 admission_ready_score==1 and Exp9507
    online_methods_ready_score==1). Independently authenticate Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af)
    and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) for shadow streams; missing shadow
    authority blocks only its own shadow branch, not the primary six arms.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9517-V806 and SCENARIO-REPORT-9517-V806, extend specs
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
    Exp9518.

    8. Seal complete primary online and retention predictions including raw pre-sigmoid logits before and after every update,
    plus label-free probability-change (>=0.05) and 0.5-crossing memberships. Emit online_predictions_ready_score=1 from valid
    causal execution and recovery regardless of gain. Run 100 percent owned unit+child statement coverage with zero exclusions,
    scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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

    Also record two strictly non-interfering V806 shadow telemetry streams alongside the existing Exp9225/Exp9244/SCoRE/p-to-e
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


    Also record three strictly non-interfering V806 shadow diagnostics without altering frozen 57-column cubic B-spline knots
    or Exp9132 primary arms: (i) pin Conformalized-KANs to exact arXiv:2504.15240 coverage intervals over the frozen spline
    head, (j) log a descriptive arXiv:2610.00985 spline-activation evolution spectrum across the ten 5-qid delayed streams,
    and (k) compute a non-interfering MACI multiplicative group-conditional conformal shadow (arXiv:2602.01285, ICLR 2026).


    Also record two strictly non-interfering V806 shadow diagnostics without altering frozen 57-column cubic B-spline knots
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


    ___PROT_V806_ADD___strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (r) a Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail token-surprise conformal risk shadow across the
    ten 5-qid delayed streams, and (s) a KAN minimax Sobolev convergence-rate (arXiv:2509.19830, ICLR 2026) and nonlinear
    risk operating-regime (OpenReview 2026) smoothness-vs-threshold diagnostic on the frozen 57-column cubic B-spline head
    without altering knots or update rules.


    V806 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (t) a Conformal Policy Control (CPC, arXiv:2603.02196, ICML 2026 Spotlight) reference-policy likelihood-ratio guard
    shadow calibrated on CAL50 over the ten 5-qid delayed streams, and (u) an Energy-Structured Low-Rank Adaptation (E2-LoRA,
    arXiv:2605.27482, ICML 2026) principal-energy subspace concentration and drift diagnostic over the 57-column cubic B-spline
    updates without altering frozen knots or update rules.


    V806 additions (strictly non-interfering shadows; frozen Exp9132 six primary arms and CAL50 promotion guard stay unchanged):
    add (v) an Online Conformal Prediction with Corrupted Feedback (arXiv:2605.20515, Wang, Zecchin & Simeone 2026) residual-filter
    + active-compensation shadow across the ten 5-qid delayed streams under injected label-delay/noise masks, and (w) a Selective
    Conformal Risk Control (SCRC, arXiv:2512.12844, Xu et al. v2 2026) accepted-subset risk-control shadow paired with the
    qualified Exp9225 selective-deferral masks. Emit flushed progress lines before/after every arm and write any file >200
    lines in <=200-line chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9503_v806_delayed_learning.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9518-decision-audit
  title: 'Exp9518: Audit primary gains, Selective-CRC (2512.12844), Verify-When-Uncertain (2502.15845), Corrupted-Feedback-OCP
    (2605.20515), CPC/E2-LoRA/Hybrid-Verified slices, and Logitext/CANUF/Implicit-CoT-EBM/Hyper-SET deferred leads'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9518_v806_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9515-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9504-decision-audit;
    V805 cascade-skipped after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py
    or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. The decision audit skipped in V789 after Exp9271 failed on five mechanical shard defects.
    Once Exp9515 admits the exact 900-answer feature views, Exp9518 independently audits Exp9516 static predictions, Exp9517
    primary and shadow online predictions, exact Brier moments, secondary CES ranking, qualified Exp9211 target-identifiability
    and label-ambiguity envelopes, qualified Exp9225 selective-deferral IPW risk and B-spline support-density calibration
    slices, qualified Exp9244 cluster-valid conformal accepted-risk bounds, CA-OCRC IPW risk, and Mycelium provenance slices,
    plus descriptive partial-verification label savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves
    (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic
    information-cost floors (arXiv:2611.20248).

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/human_contrast_9141.py;
    python/carnot/reporting/conformal_risk_9244.py; python/carnot/verify/restricted_decision_audit_8210.py; results/experiment_9211_v784_label_ambiguity.json;
    results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json

    TASK:

    Exp9518: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification
    and rare-error bounds. Deliver results/experiment_9504_v806_decision_audit.json. Implement scripts/experiments/experiment_9504_v806_decision_audit.py
    using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM;
    current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9515 admission_ready_score==1). Check
    Exp9516 static_predictions_ready_score and Exp9517 online_predictions_ready_score independently; audit either complete
    branch even if the other is absent or blocked. Independently authenticate Exp9211, Exp9225 and Exp9244 authorities; missing
    secondary authority blocks only its own secondary branch.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9518-V806 and SCENARIO-REPORT-9518-V806, extend specs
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

    Include descriptive V806 audit slices (strictly non-gating; never modifying frozen Exp9126/Exp9132 primary bounds) for:
    KAN-CL per-knot stability-plasticity (arXiv:2605.12306), CSA Ville e-process anytime-valid risk (arXiv:2605.20270), configuration-shift
    coverage sensitivity (arXiv:2608.01460), Density Ridge calibration-scarcity sensitivity beside CAL50 (arXiv:2606.10198),
    CAP per-instance conformal abstention utility curve across accept/reject/escalate thresholds (arXiv:2502.06884), dense-versus-sparse
    spline knot calibration audit (arXiv:2503.01195, arXiv:2511.08570), and documented post-panel Energy-Based Reasoners (arXiv:2611.08977)
    and thermodynamic free-energy / spectral-form-factor (arXiv:2606.19404) reference notes, plus descriptive V806 slices
    for KAC RBF-vs-B-spline continual head stability (arXiv:2503.21076) and limited-feedback online conformal selection (arXiv:2605.14953,
    arXiv:2608.07139), and documented post-panel reference notes for Distributional EBM structured verification (arXiv:2605.18871),
    Energy-guided Recursive Models (arXiv:2607.10128), CRV computational-graph CoT verification (arXiv:2510.09312), hidden-state
    self-verification probes (arXiv:2504.05419), Specification-Guided Generation (arXiv:2610.41511), MathConstraint (arXiv:2605.08498),
    plus descriptive V806 slices for interleaved tau-delayed ACI and Delay-to-Memory Ratio r = tau / L (arXiv:2609.07251)
    and Conformalized-KAN / SVGP-KAN uncertainty intervals, and documented post-panel reference notes for Diffusion-LM Finite-Automata
    Constrained Decoding (arXiv:2607.07026, NeurIPS 2026), Thinking Before Constraining In-Writing (arXiv:2601.07525), Thermodynamic
    Signatures of Reasoning (arXiv:2606.13455), and DiffuTruth (arXiv:2602.11287), plus V806 non-interfering descriptive slices
    for GURI gray-box token-identity hallucination detection (arXiv:2610.19996) over designated raw-vector candidate tokens,
    Geometry-Calibrated Conformal Abstention (arXiv:2604.27914), Staggered Integral multi-step online conformal horizon coverage
    (Oct 2026), and LACE loss-adaptive capacity triggers (Mar 2026), plus documented post-panel reference notes for External
    Observers cross-model span-level probing (arXiv:2610.02066), CHARM attention-graph GNNs (arXiv:2509.24770, ICLR 2026),
    Specification-Guided Generation (arXiv:2611.00843), and HardNet++/CAffNet/LNS+ConsFormer neural CSP layers.


    Also emit non-interfering V806 descriptive audit slices for MACI multiplicative group-conditional conformal calibration
    (arXiv:2602.01285, ICLR 2026), exact Conformalized-KAN intervals (arXiv:2504.15240), and KAN spline-activation evolution
    (arXiv:2610.00985), plus documented post-panel reference notes for Enoki claim/span verification (arXiv:2609.00581), EMFuse
    energy-additive policy fusion (ICLR 2026), FlowScore directed acyclic reasoning-graph auditing (ICML 2026), The Reasoning
    Trap tool-hallucination study (ACL/OpenReview 2026), GNNev incremental constraint verification (FM 2026), and Type-Constrained
    Code Generation (arXiv:2504.09246).


    Also emit non-interfering V806 descriptive audit slices (never altering frozen Exp9126/Exp9132 primary bounds) for ExAUL
    adversarial-bandit conformal abstention (arXiv:2506.14067, NeurIPS), TAPS answering-ability versus distinguishing-ability
    risk decomposition (arXiv:2610.16318), Judge-Retrieve-or-Abstain finite-sample Clopper-Pearson FDR versus escalation routing
    (arXiv:2608.17994, COLM 2026), and Multilevel-KAN spline-vs-power-ReLU conditioning (arXiv:2603.04827), plus documented
    post-panel reference notes for EBFT feature-matching energy fine-tuning (arXiv:2603.12248), LaSEr-Edit EBM span-level
    error localization (arXiv:2407.00740), and HalluScoring 2026 unseen-LLM verification (arXiv:2609.38355). Also add strictly
    non-interfering V806 descriptive slices for OLCP-Hedge localized online conformal coverage (arXiv:2605.05497), HG-CRC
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


    ___PROT_V806_ADD___strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds
    stay unchanged): add descriptive audit slices for Tail-CRC (arXiv:2611.31065, Nov 2026) single-pass upper-tail surprise
    risk control, CompCRC (Sun et al., Nov 2026) additive multi-stage cascade risk-budget decomposition, KAN Sobolev convergence
    and nonlinear risk regimes (arXiv:2509.19830, ICLR 2026; OpenReview 2026), Differentiable Coherent Factuality retention-vs-risk
    trade-offs (arXiv:2604.20098, ICML 2026), and Chance-Constrained Inference three-way Feasible/Infeasible/Undecided certification
    (arXiv:2602.01637, TMLR 2026), plus deferred post-panel reference notes for Specification-Guided Decoding (arXiv:2611.02507),
    EnFlow energy-guided flow generation (arXiv:2512.22597), An Energy-Based Perspective on ML (arXiv:2611.14383, Dai & Du),
    and EBT Reading Difficulty (Dotlacil & Takmaz, EMNLP 2026, citing 2507.02092).


    V806 additions (strictly descriptive slices and deferred reference notes; frozen Exp9126 features and primary bounds stay
    unchanged): add descriptive audit slices for Conformal Policy Control (arXiv:2603.02196, ICML 2026 Spotlight) reference-policy
    likelihood-ratio risk control, E2-LoRA (arXiv:2605.27482, ICML 2026) principal-energy drift concentration, and Hybrid
    Verified Decoding (arXiv:2606.01019) payoff-guided verification-allocation cost curves, plus exact arXiv:2609.23742 constrained-decoding
    semantic-gap pin and deferred post-panel reference notes for Boltzmann Attention (arXiv:2606.12478, learnable Ising couplings),
    Fast Weight Attention for Continual Learning (arXiv:2608.27072), VERGE SMT Minimal Correction Subsets refinement (2026),
    and GraphKAN (OpenReview 2026).


    V806 additions (strictly non-interfering descriptive audit slices; frozen primary Exp9126/Exp9132 acceptance bounds stay
    unchanged): add descriptive slices for (1) Selective Conformal Risk Control (arXiv:2512.12844) accepted-subset coverage
    and risk bounds on TEST100, (2) Verify when Uncertain (arXiv:2502.15845, Xue et al. 2026) two-stage uncertainty-triggered
    escalation accuracy-vs-verification-fraction curve alongside Hybrid Verified Decoding (2606.01019), and (3) Corrupted-Feedback
    OCP (arXiv:2605.20515) sensitivity summary; record deferred post-panel reference notes for Logitext (2602.18095), CANUF
    (2601.12442), Neuro-Symbolic Compliance (2601.06181), NeuroSCA (2603.01272), Energy-Based Calibration for Implicit CoT
    (2511.07124), and OpenReview 2026 Hyper-SET / CEM. Emit flushed progress lines and write any file >200 lines in <=200-line
    chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9504_v806_decision_audit.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9519-complete-cost
  title: 'Exp9505: Measure complete service costs and operation-matched hardware limits'
  phase: 4
  track: hardware
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9519_v806_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9511-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9505-complete-cost; V805
    cascade-skipped after Exp9493''s _YAML_CACHE regression, which Exp9507 repairs without weakening pytest_memory_watchdog.py
    or any assertion.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Complete-service cost measurement skipped in V789 after Exp9271 failed on five mechanical
    shard defects. After Exp9511 qualifies frozen unsloth/Qwen3.8-27B-GGUF forwards on GPU0, Exp9519 times every eligible
    raw-text verification and durable continuous-learning service end-to-end and maps measured nonoverlapping component fractions
    to actual supported hardware operations (preserving KV260 k_max<=5, PolarFire CPU, GateMate JTAG blocker, and V789/V793
    literature leads: 2611.20248 Logarithmic Thermodynamic Cost, 2611.08072 Coupled Ising Curvature, NoahBSchwartz/Optimal_KAN_Abstractions,
    d2k-daniel/KAN_Analysis, zachbe/digial-ising, 2512.12850 KANELÉ LUT-KAN FPGA, 2607.00170 Scaling Up Thermodynamic AI,
    2610.03972 Ising Machines Review, 2609.15439 Online Local Thermodynamic Learning, 2611.17309 CRAM, Extropic Z1/XTR-0/CHIPS
    LOI, and ___PROT_V806_HW_LEADS___ 2602.23455 BiKA multiply-free comparator+accumulator FPGA KAN, 2604.03345 KAN RM/BOPs/NABS
    complexity, multi-FPGA million-p-bit boundary exchange, Snowball dual-mode MCMC FPGA Ising, VlaDexa/burn-efficient-kan,
    tchaumeny/RustIsing, GreatDrake/jem-jax, higher-order multi-state FPGA Ising multiplexers with parallel tempering, multi-FPGA
    million-p-bit networks, cryptopatrick/jax-rs, and jeertmans/extending-jax — ICCAD FPGA-ASIC Ising orchestration co-design,
    KANELÉ FPGA ''26 LUT-KAN (arXiv:2512.12850), remigenet/TKAN JAX backend, and Extropic Z1 Stick/Card specs — plus ___PROT_V806_HW_LEADS___
    Anechoic Onsager-corrected sub-0.1 ms Alveo V80 FPGA dense Max-Cut (arXiv:2610.13368), Scaling Up Thermodynamic AI Models
    (arXiv:2607.00170), Probabilistic Algorithms for Ising Machines (arXiv:2610.03972, Nature Reviews EE), speed1313/jaxkan,
    and Extropic $75M CHIPS R&D LOI CMOS TSU fabrication — plus V799 hardware leads: Programmable Probabilistic Computer with
    1,000,000 p-bits multi-FPGA network (arXiv:2606.25313), Thermodynamic Kolmogorov-Arnold Model T-KAM exact inverse-transform
    sampling (arXiv:2507.02701), FPGA-ASIC Ising orchestration co-design (arXiv:2602.15985), and Logical Intelligence Kona
    1.0 + Aleph orchestration framework — logged strictly as external leads with zero local FPGA/TSU timing or speedup claims).

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md;
    ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md;
    scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py;
    python/carnot/reporting/complete_cost_9150.py; python/carnot/reporting/online_methods_9132.py; research-hardware-wishlist.md;
    ops/known-issues.md

    TASK:

    Exp9519: Measure complete service costs and operation-matched hardware limits. Deliver results/experiment_9505_v806_complete_cost.json.
    Implement scripts/experiments/experiment_9505_v806_complete_cost.py using existing library seams. MODEL_SPECS: [{{"hf_id":
    "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation.
    Use frozen Qwen teacher-forced forwards only; generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9511 logit_runtime_ready_score==1). Resolve
    cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer
    and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run
    with gate_check_summary.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9519-V806 and SCENARIO-REPORT-9519-V806, extend specs
    first, and write failing controls before code.

    4. Inventory exact source, admission, static (Exp9516) and online (Exp9517) readiness. Measure each eligible service independently;
    scientific benefit is not a timing prerequisite. If no service is eligible, write terminal blocked evidence with exact
    gate_check_summary.

    5. Use original first 20 TEST qids / all 60 siblings, three fresh processes, and order seed 776108. Match scientific probabilities
    within atol 1e-5 / rtol 1e-4 and typed decisions exactly. Separate cold load, warm uncached raw-text verification, and
    cached-feature head timing, including tokenization, GPU forwards, transfers, float64 statistics, transforms, scores and
    serialization.

    6. For available online service, time initialization, proposals, all CAL guard scans, rejected updates, atomic write/fsync,
    acknowledgment, final drain, and E2E-020 recovery across all six arms. Preserve censored units and complete denominators.

    7. Map measured nonoverlapping component fractions to CPU, GPU, and future native/FPGA/TSU kernels. Compute Amdahl ceilings
    1/(1-f) from actual measured fractions only (noting f>=0.99 for 100x and f>=0.90 for 10x; unknown fractions stay unknown).
    Preserve KV260 k_max<=5 Ising fabric boundary, PolarFire Linux CPU boundary, and GateMate unchanged physical/JTAG 0xffffffff
    blocker (no repeated identical probe). Record 2611.20248, 2611.08072, Optimal_KAN_Abstractions, KAN_Analysis, digial-ising,
    2512.12850, 2607.00170, 2610.03972, 2609.15439, 2611.17309, 2608.00859 (SparseKAN ZCU104), 2512.18921 (Concurrent FPGA
    KAN), 2508.17440 (k-local Ising/KAN), AndresCdo/kan-rust, FhG-IISB/foundax, Magic-Man-us/RustPhysicsEngine, and Extropic
    Z1/XTR-0 honestly as future operation-mapping leads only, never as local measurements or speedup claims.

    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format,
    strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.

    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds.
    Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with
    heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md.
    Do not activate a queue or publish externally.

    REQUIRED ARTIFACT FIELDS:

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

    - cost_inventory_ready_score: integer 0/1; principle: Complete availability accounting survives upstream failure.

    - service_cost_ready_score: integer 0/1; principle: Whole raw-text service requires actual matched outputs and complete
    clocks.

    - adaptation_cost_ready_score: integer 0/1; principle: Durable guard and feedback work belongs in learning cost.

    - cost_rows: unit, arm, cold/warm boundary, component clocks, complete clock and censor reason; principle: A head-only
    speedup cannot stand in for end-to-end benefit.

    - hardware_operation_rows: actual supported operation, measured fraction, Amdahl ceiling or unavailable reason; principle:
    Hardware recommendations require matching work.


    Also record V800/V801 external sampling leads honestly (zero local FPGA/TSU speedup claims): Multilevel Generative Ising
    Samplers (arXiv:2503.08918) and Discrete Flow Matching for Ising Spin States (arXiv:2503.08063) for critical slowing-down
    tau_int mitigation, plus dcharlot-physicalai-bmi/ferrotherm (pure-Rust block-Gibbs/PT Ising) and remigenet/KAMoE (JAX
    KAN MoE) plus V802 external operation-mapping leads (zero local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning
    via Spline Locality in KANs (arXiv:2602.02056, ICML 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog
    Ising machine (arXiv:2602.05595), UCCI cost-optimal cascade routing escalation-cost model (arXiv:2605.18796), Extropic
    Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical Intelligence Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU,
    and GateMate 0xffffffff.


    Also record V800/V801 external sampling leads honestly (zero local FPGA/TSU speedup claims): IsingFormer learned parallel-tempering
    proposals (arXiv:2509.23043), Unified Performance-Cost Landscape of Parallel p-bit Ising Machines Based on Update Dynamics
    (arXiv:2604.01564), Extropic Z1T hardware-software co-design for sparse TSU networks, uulm-mrm/energy-flow-classifier
    (EBM + Flow Matching), and edisanch/extropic-thrml-exploration (JAX block-Gibbs Ising + THRML) plus V802 external operation-mapping
    leads (zero local FPGA/TSU speedup claims): Ultrafast On-Chip Online Learning via Spline Locality in KANs (arXiv:2602.02056,
    ICML 2026, <100 ns FPGA B-spline updates), CAIM adaptive controllable analog Ising machine (arXiv:2602.05595), UCCI cost-optimal
    cascade routing escalation-cost model (arXiv:2605.18796), Extropic Z1/Z1T/Torx/Thermalizers/Thermo RSI, and Logical Intelligence
    Kona 1.0 + Aleph beside KV260 (k_max<=5), PolarFire CPU, and GateMate 0xffffffff.


    V803 external hardware leads (strictly external leads; zero local FPGA/TSU speedup claims): log Online Local Learning
    for Generative Thermodynamic Computing (arXiv:2609.15439, local Onsager-Machlup per-step coupling updates), A Computational
    Phase Transition for Learning-to-Sample from Ising Models (arXiv:2605.24752, spectral threshold), Probabilistic Computers
    for Neural Quantum States (arXiv:2512.24558, multi-FPGA sparse Boltzmann dual-sampling), peapods (arXiv:2602.19045, Rust
    finite-size-scaling Ising), lockwo/isax, Sony/energy-transformer, and Dicklesworthstone/frankenjax beside KV260 (k_max<=5),
    PolarFire CPU, and GateMate 0xffffffff.


    ___PROT_V806_EXT_HW___ (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log GPU-CFR (Boning Li &
    Longbo Huang, Sep 2026, static-dataflow CUDA-graph compiled CFR) and cpennetier/spectral-graph-diffusion (GitHub, JAX/Flax
    denoiser paired with native Rust/PyO3 spectral verifier) alongside Extropic Z1/Z1T (269,568 p-bits, 16-neighbor chromatic
    Gibbs, heterogeneous decode disaggregation) and Logical Intelligence Kona 1.0 + Aleph.


    V806 external hardware and architecture leads (strictly external leads; zero local FPGA/TSU/GPU-CFR speedup claims): log
    Hybrid Verified Decoding (arXiv:2606.01019) payoff-guided verification-allocation cost model, Boltzmann Attention (arXiv:2606.12478)
    learnable Ising-coupling hardware mapping, ucla-mobility/EnerGS (ICML 2026), Extropic Z1/Z1 Thermo Compute Stick (>500k
    p-bits M.2)/Z1 Accelerator Card (>4M p-bits PCIe)/Z1T heterogeneous classical-thermo transformer pipeline, and Logical
    Intelligence Kona 1.0 + Aleph Lean 4 formal verification (>99% PutnamBench; ArkLib zkEVM libraries) beside KV260 (k_max<=5),
    PolarFire CPU, and GateMate 0xffffffff.


    V806 additions (strictly external hardware/cost reference leads; zero local FPGA, TSU, or GPU-CFR speedup claims): compute
    non-interfering two-stage escalation amortized cost from Verify when Uncertain (arXiv:2502.15845) alongside Hybrid Verified
    Decoding (2606.01019), and log Parallelizing CFR (arXiv:2605.14277, Kim & Sandholm 2026) matrix-CFR, GreatDrake/jem-jax,
    Extropic Z1/Z1T, and Logical Intelligence Kona 1.0/Aleph strictly as external operation-mapping leads. Emit flushed progress
    lines before/after every process timing run and write any file >200 lines in <=200-line chunks.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9505_v806_complete_cost.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9520-capstone
  title: 'Exp9520: Reconcile fourteen V806 outcomes and exact continuation boundaries'
  phase: 4
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.806
  deliverable: results/experiment_9520_v806_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  operator_override: '2026-05-29 operator directive (standing): versioned milestone-close capstone continuation for 2026.11.806
    after V805 Exp9506 reconciliation.'
  prompt: 'CONTEXT:

    Work in {project_root} on {date}. Unconditionally reconcile all fourteen V806 tasks (Exp9507 through Exp9520) and preserve
    the authenticated V790-V792 record: V790 Exp9296 (sha256:f1305aa957e2776af69e02d3d7845d8d7ba1a0f8528da41c93456ecf59ab6be8)
    passed reconciliation_ready_score=1; V791 Exp9297 (sha256:dc4fa4827bfd906141bff48ce9b336dfb36c2366186229585dd167c483bbe75c)
    blocked on planner mismatch and v788 timeout while Exp9300 (sha256:0f0900b09a3d56852887208b9c3dd2f3fea8e3bf36466b4da4a0506338e06d80)
    passed victris_conformal_belief_ready_score=1; V793 Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9)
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

    EXISTING CODE TO READ FIRST:

    research-references.md (V806 planning scan); openspec/change-proposals/research-roadmap-v804-queue-preserved-20261126.yaml;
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

    TASK:

    Exp9520: Reconcile fourteen V806 outcomes and exact continuation boundaries. Deliver results/experiment_9506_v806_capstone.json.
    Implement scripts/experiments/experiment_9506_v806_capstone.py using existing library seams. MODEL_SPECS: []. Requested
    inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.

    CONCRETE STEPS:

    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or
    subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60
    seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most
    200 lines; send a progress message between calls. Never use one huge tool call.

    2. PRECONDITIONS: authenticate both complete V806 contracts and all fourteen task outcomes in order (exp9507 through exp9520).
    Accept canonical primaries or explicitly identified scheduler skips; absent scientific primaries remain absent. No positive
    upstream gate applies to this unconditional capstone.

    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9520-V806 and SCENARIO-REPORT-9520-V806, extend specs
    first, and write failing controls before code.

    4. Preserve V789-V792 history explicitly: Exp9270 passed corpus_scan_ready_score=1 across 775,834 files; Exp9271 ran 1,226
    nodes and exposed five mechanical shard defects; Exp9296 passed reconciliation_ready_score=1; Exp9300 passed victris_conformal_belief_ready_score=1;
    V793 Exp9325 (sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9) passed all six gates across 16/16
    shards; Exp9326 (sha256:b890aeb3fdc3e575e054d01b9176a563a3681bd748826e363b7d68119cd2c4a6) passed five_defect_controls=True
    and 12/13 Exp9271 shards before disqualifying on 4 residuals; Exp9327 (sha256:5d698d50669f23a66727f75501fc75cb451d1b1c3314d1b1977573327342c750)
    gate-blocked; Exp9328/Exp9338 skipped on pre-tests; V792 Exp9314 (sha256:b6fb1e37ce660a0068bab47e9980d6981d3a1cb60e0e0dc7ca73b850379706c9)
    passed victris_td_calibration_ready_score=1 offline.

    5. Account for all fourteen V806 outcomes in exact order: isolated V780-V806 roots and compact 17-shard contract parity
    (Exp9507), four-item residual Exp9326 validation closure (Exp9508), complete 1,226+ node validation union (Exp9509), independent
    Victris depth-limited CFR+ opponent-mixture search (Exp9510), frozen Qwen runtime and three shards (Exp9511-Exp9514),
    exact 900-answer admission (Exp9515), static five-arm energy decisions (Exp9516), six-arm continuous delayed learning
    with E2E-020 recovery plus Exp9225/Exp9244/SCoRE/coverage-collapse shadows (Exp9517), multi-lens decision audit with CRC
    feasibility and SCoRE e-value bounds (Exp9518), and complete service costs with hardware operation limits (Exp9519). Keep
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


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9506_v806_capstone.py
    --date {date}


    Do NOT push. Do NOT modify scripts/research_conductor.py.'
```
