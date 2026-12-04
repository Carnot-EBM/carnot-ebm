# Carnot Research Roadmap v829: V828 Retained All-3 HaluEval/dialogue Shards & L_pad=512 Runtime, Clean 900-Item Dialogue Admission & Sealed TEST300 SCRC-Fixed Localized Contrastive Energy & Cross-Dataset Audit, Shifted Self-Learning, Dialogue Native Service Cost & Rust Parity, HaluEval/qa Authority & 3-Shard Logits, and Victris v30

**Milestone:** 2026.12.829
**Created:** 2026-12-04 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.828, complete (`experiments_completed=13` in `results/operational_retro_2026_12_828.json`, `sha256:2fec48009055f2822cbb269ed3acfd11fa4ecd287e83f13b9562139463751bdf`, `205.2 min` total, zero adversarial flags). All 13 tasks finished cleanly: `Exp9796` contract, `Exp9797` admission (`0.0` recompute diff), `Exp9798` Victris `v29_exp9798`, `Exp9799` static heads, `Exp9800` shifted self-learning (`0.0` E2E-020 exit-73 resume diff), `Exp9801` honest scientific null on open-domain `HaluEval/general` `TEST300`, `Exp9802` native service cost (`0.0` drift, `100%` parity), `Exp9803` pure-Rust parity (`<=7.22e-16`, `0` unsafe, `25.74x` descriptive batch speedup), `Exp9804` `HaluEval/dialogue` cohort authority (900 items, `<=282` tokens, 50/50 balanced, unopened labels), `Exp9805`–`Exp9807` all three `HaluEval/dialogue` GPU1 shards (`0.0` spot-check error, 1,800 live forwards, 90 raw `.npy` pairs), and `Exp9808` capstone (`milestone=2026.12.828`).
**Execution contract:** Exactly **13 tasks, Exp9809 through Exp9821**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V828 preserved queue](research-roadmap-v828-queue-preserved-20261204.yaml) (`sha256:14bb63d30d7cf51553166b1abdc03be5c48d6e16a2679d494811673941a0c70a`) and [V828 preserved design](research-roadmap-v828-preserved-20261204.md) (`sha256:31186b68291243b3705fb980861cb15004f6629734807df3baa41d4cd00f6665`) are saved byte for byte alongside `openspec/change-proposals/v828-contract-inputs.json` (`sha256:5bfefd5f8980c7f116095880f378ff5f7c91bd33d95d920d7360e32020ca0e99`), `openspec/change-proposals/v828-capstone-inputs.json` (`sha256:60ce9e7141bc23298676e0de46d546181d5dbe8a8566341a65a97cfab034ff5c`), `results/operational_retro_2026_12_828.json` (`sha256:2fec48009055f2822cbb269ed3acfd11fa4ecd287e83f13b9562139463751bdf`), and all 13 V828 artifacts (`Exp9796`–`Exp9808`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V828 proved and why V829 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V828 Contract (`Exp9796`) & Capstone (`Exp9808`) | **BOTH PASSED (`contract_ready_score=1`, `reconciliation_ready_score=1`, zero flags):** read-only `historical_contract_inputs.py`, AST importer checks, five-asset retention, and exact `milestone=2026.12.828` assertion. | Does not qualify V829's 13-task contract or retain `Exp9804`–`Exp9807` dialogue assets and `Exp9799` transfer heads directly. |
| `HaluEval/general` Static + Audit (`Exp9797`, `Exp9799`, `Exp9801`) | **HONEST SCIENTIFIC NULL (`audit_complete_score=1`, `44/300` errors):** linear `localized_contrastive_energy` beat `probability_length_rich` on short (`0.6716` vs `0.5971`) and medium (`0.5145` vs `0.4203`) responses but dropped on long open-domain responses (`0.4695` vs `0.7663`), yielding `0.5000` overall; `combined_rich` reached `0.5973` (`CI95 [+0.0081, +0.1895]` over linear `lce`); nonlinear `svgp_kan_energy` (`0.5604`) and `kan_tsl_energy` (`0.5576`) gained `+13pp` on long responses. | Forensic audit exposed a symmetric-residual `conformal_radius=0.745..0.844` dead-zone (`p+r<0.5` forced `0/300` accepted on all 8 static arms) and open-domain `HaluEval/general` lacks grounding knowledge. V829 fixes the dead-zone (`accept_lte=0.1` + `SCRC` `2512.12844`) and audits knowledge-grounded, 50/50-balanced `HaluEval/dialogue` (`~150` errors). |
| Shifted Self-Learning (`Exp9800` -> `Exp9801`) | **STRONG CALIBRATION ADAPTATION, UNDERPOWERED AUROC:** 2-parameter `adaptive_scale_bias` cut `TEST300` Brier `0.5927 -> 0.1266` (`CI95 [+0.4098, +0.5192]`, `accepted_error=0.0769`), `adaptive_localized_energy` reached `0.5850` AUROC (`+7.27pp` vs `adaptive_probability_length_rich`, `CI95 [-0.0270, +0.1732]`), and real E2E-020 exit-73 recovery hit `0.0` resume diff. | `shifted_learning_signal_score=0` on 44-error `HaluEval/general`. V829 `Exp9813` tests `V828 general prior -> HaluEval/dialogue STREAM450` at 3.4x higher error power. |
| Native Service Cost (`Exp9802`) & Pure-Rust Parity (`Exp9803`) | **BOTH PASSED (`service_cost_ready_score=1`, `rust_parity_ready_score=1`):** `0.0` 3-process GPU1 drift, `100%` native parity, Amdahl LLM ceiling `4.61x`, zero-unsafe Rust parity `<=7.22e-16`, `100%` decision agreement, `25.74x` descriptive batch speedup (`12.79 ms` vs `0.50 ms`). | Measured on `HaluEval/general` heads only; does not cover `HaluEval/dialogue`, `SCRC` thresholds, or cross-dataset transferred heads (`Exp9815`–`Exp9816`). |
| `HaluEval/dialogue` Cohort + 3 Shards (`Exp9804`–`Exp9807`) | **ALL FOUR PASSED (`dialogue_cohort_authority_ready_score=1`, `dialogue_logits_a/b/c_ready_score=1`):** 900 unexposed knowledge-grounded items, 1,800 live GPU1 forwards, 90 raw `.npy` pairs, `0.0` spot-check error, `0` label access. | Retained directly by V829 `Exp9809` (`~104 min` saved). `Exp9804` spent `950s` in exposure scan; V829 `Exp9817` profiles a fast streaming scan on `HaluEval/qa`. |
| Victris `v29_exp9798` (`Exp9798`) | **PASSED (`victris_v29_ready_score=1`, `verdict_class=null` offline, `max_tick_ms=1.532 <= 1000ms`):** qualified `ExAUL`, Geometry-CA, and `Conformalized-KANs` across 29 generations. | Offline only (`arena-sim` absent); does not yet include `SCRC` (`2512.12844`), `OCPQ` (`2608.07139`), or `TECP` (`2509.00461`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`): auditing `localized_contrastive_energy` on a knowledge-grounded, 50/50-balanced unexposed corpus (`HaluEval/dialogue`) and fixing V828's conformal dead-zone.** All four `HaluEval/dialogue` assets (`Exp9804`–`Exp9807`) plus `Exp9774` runtime and `Exp9799` general heads are retained directly inside `Exp9809`. `Exp9810` admits all 900 dialogue items with 90-pair float64 cold recompute (`diff<=1e-12`). `Exp9812` replaces V828's broken `p+r<0.5` symmetric-residual dead-zone with `Exp9804`'s `accept_lte=0.1`/`reject_gte=0.9` rule plus two-stage **Selective Conformal Risk Control (`SCRC`, `2512.12844`)** certification on `CAL150`, sealing 10 dialogue and cross-dataset transfer arms before `Exp9814` opens `TEST300` once (`N=300`, 10,000 paired bootstrap draws, `seed=9804`).
2. **FR-06 / FR-11: autonomous continuous self-learning under genuine prevalence + grounding shift (`HaluEval/general -> HaluEval/dialogue`) and Victris v30.** `Exp9811` advances Victris to `v30_exp9811` with `SCRC` (`2512.12844`), `OCPQ` (`2608.07139`), `TECP` (`2509.00461`), and 30-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9813` adapts `V828 HaluEval/general` TRAIN-only priors causally across `HaluEval/dialogue STREAM450` (15 delayed blocks of 30, `CAL150` logloss guard, real E2E-020 exit-73 recovery `0.0` diff, non-interfering V829–V825 shadows).
3. **FR-05 / FR-08 / NFR-01 & Multi-Domain Corpus Pipeline: dialogue native service cost, pure-Rust SCRC/transfer parity, and third grounded corpus (`HaluEval/qa`).** `Exp9815` benchmarks 3 fresh GPU1 processes on 100 sealed dialogue `TEST300` items (`0.0` drift, `100%` parity, full `gpu_telemetry`, `runner_selection`, profiled `phase_timings_s`), measures V829 guard overhead, and maps external hardware/solver leads. `Exp9816` implements zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9816.rs` proving `<=1e-12` parity across linear, KAN-TSL, cross-dataset transfer, and `SCRC` decisions on all 900 dialogue items. Phase 4 (`Exp9817`–`Exp9820`) seals unexposed `HaluEval/qa` (`<=512` tokens, fast-profiled exposure scan) and collects all three deterministic GPU1 shards for zero-GPU auditing in V830.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V829. Generator weights stay frozen.

## Research recorded before experiment design

The V829 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-04 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Selective Conformal Risk Control (`SCRC`)* ([`arXiv:2512.12844`](https://arxiv.org/abs/2512.12844)) | Active two-stage controller in `Exp9811` (`v30_exp9811`), `CAL150` selective risk certification in `Exp9812` & `Exp9814`, pure-Rust threshold parity in `Exp9816`, overhead slice in `Exp9815` | External 1000 ms reply gate only in `Exp9811`; `CAL150`-sealed only in `Exp9812`/`Exp9814` |
| *Online Conformal Prediction Beyond Feedback (`OCPQ`)* ([`arXiv:2608.07139`](https://arxiv.org/abs/2608.07139)) | Active partial-monitoring query controller in `Exp9811`, non-interfering shadow in `Exp9813`–`Exp9814`, overhead slice in `Exp9815` | Never alters primary static or online bounds |
| *TECP: Token-Entropy Conformal Prediction* ([`arXiv:2509.00461`](https://arxiv.org/abs/2509.00461)) & *CAP* ([`arXiv:2502.06884`](https://arxiv.org/abs/2502.06884)) | Active `TECP` guard in `Exp9811`, diagnostic in `Exp9812`, non-interfering `TECP`/`CAP` shadows in `Exp9813`–`Exp9814`, overhead slice in `Exp9815` | Diagnostic/shadow only on dialogue; never alters sealed `Exp9804` gates |
| *EPR* ([`arXiv:2509.04492`](https://arxiv.org/abs/2509.04492)), *HalluField* ([`arXiv:2509.10753`](https://arxiv.org/abs/2509.10753)), *Free-Energy Signatures (`Fes`)* ([`arXiv:2606.19404`](https://arxiv.org/abs/2606.19404)), OpenReview *DCF* / *Effective Rank* / *Shapley NEAR*, HF *DiffuTruth* / *sAwMIL* / *CLIFT* / *LYNX* / *CPR* | Non-interfering logit diagnostics (`EPR`/`HalluField`) in `Exp9812` and deferred reference leads in `Exp9814` | Reference/diagnostic only; zero changes to sealed `Exp9804` protocol |
| *1M p-bit 18-FPGA* ([`arXiv:2606.25313`](https://arxiv.org/abs/2606.25313)), *KANELÉ* ([`arXiv:2512.12850`](https://arxiv.org/abs/2512.12850), FPGA '26 Best Paper), *Concurrent NK-KAN FPGA* ([`arXiv:2512.18921`](https://arxiv.org/abs/2512.18921)), *KAN HW Complexity* (`2604.03345`), *RRAM-ACIM KAN* (`2509.05937`), *Casper* (`2611.33527`), Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, `VlaDexa/burn-efficient-kan`, `srigas/jaxKAN`, `lockwo/isax`, `cryptopatrick/jax-rs`, `Dicklesworthstone/frankenjax` | External hardware and solver operation-mapping leads in `Exp9815` and pure-Rust parity context in `Exp9816` | External leads only; zero local FPGA, analogue, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained V826-V828 assets: Exp9774 L_pad=512 GPU1 runtime, Exp9804 HaluEval/dialogue cohort, Exp9805-Exp9807 dialogue Shards A/B/C, Exp9799 frozen general heads"]
  P["Validation Gate Policy (current_milestone_only_v1) + target_model Provenance + Read-Only historical_contract_inputs.py + Retro Phase/GPU Telemetry"]
  C["Exp9809: V829 13-task contract, V780-V828 isolation, retain Exp9774 + Exp9804 + Exp9805-Exp9807 + Exp9799"]
  M["Exp9810: Clean 900-item HaluEval/dialogue admission + 90-pair cold recompute (diff<=1e-12) + zero label access"]
  V["Exp9811: Victris v30 SCRC (2512.12844), OCPQ (2608.07139), TECP (2509.00461), 30-Gen Conformal Elo"]
  S["Exp9812: Dialogue prospective static arms (SCRC-fixed accept_lte=0.1, 8 dialogue + 2 frozen general transfer heads, TRAIN450/CAL150)"]
  L["Exp9813: Cross-domain shifted self-learning (V828 general prior -> dialogue STREAM450) + E2E-020 exit-73 recovery + V829-V825 shadows"]
  E["Exp9814: One-shot sealed dialogue TEST300 audit (N=300, 10k bootstrap, seed=9804, GAP-ORACLE-DISTINCT + transfer + SCRC + CRC phase)"]
  K["Exp9815: Native flash_attn=True L_pad=512 dialogue complete-service cost (3 GPU1 procs, 0.0 drift, 100% parity) + external HW/solver map"]
  R["Exp9816: Zero-unsafe pure-Rust dialogue linear + KAN-TSL + transfer + SCRC scorer (<=1e-12 parity on 900 items, FR-05/FR-08/NFR-01)"]
  Q["Exp9817: Fast-profiled HaluEval/qa cohort authority (900 items, <=512 tokens, zero overlap, tokenizer-metadata target_model)"]
  QA["Exp9818: HaluEval/qa Shard A (0:300, 600 GPU1 forwards, 30 raw pairs, profiled telemetry)"]
  QB["Exp9819: HaluEval/qa Shard B (300:600, 600 GPU1 forwards, 30 raw pairs, profiled telemetry)"]
  QC["Exp9820: HaluEval/qa Shard C (600:900, 600 GPU1 forwards, 30 raw pairs, profiled telemetry)"]
  Z["Exp9821: Unconditional 13-outcome V829 capstone reconciliation (assert milestone==2026.12.829) preserving V789-V828 lineage"]
  P --> C
  O --> C
  C --> M
  M --> S --> E
  M --> L --> E
  C -. "static & general-head authorities" .-> S
  C -. "online & general-head authorities" .-> L
  C --> K
  S --> K
  L --> K
  M --> R
  S --> R
  C --> Q
  C --> QA
  C --> QB
  C --> QC
  Q --> QA
  Q --> QB
  Q --> QC
  E --> Z
  K --> Z
  R --> Z
  QA --> Z
  QB --> Z
  QC --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp9804` sealed `HaluEval/dialogue` `TRAIN450/CAL150/TEST300` roles before label access, and `TEST300` labels remain unopened until `Exp9814` authenticates `Exp9812` and `Exp9813` seals. `Exp9817` seals `HaluEval/qa` roles before label derivation, and `Exp9818`–`Exp9820` keep QA labels strictly unopened (`label_access_count=0`). All four GPU tasks (`Exp9815`, `Exp9818`–`Exp9820`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V829 Contract (Retaining All 6 Upstream Assets), Clean 900-Item Dialogue Admission, and Victris v30 (Exp9809–Exp9811)

`Exp9809` qualifies the 13-task V829 (`2026.12.829`) contract, isolates V780–V828 data-driven in `v829-contract-inputs.json` without modifying `historical_contract_inputs.py`, and directly retains `Exp9774` runtime, `Exp9804` dialogue cohort, all three passed dialogue shards (`Exp9805`–`Exp9807`), and `Exp9799` frozen general heads, saving ~104 minutes of duplicate work.

`Exp9810` admits all 900 unexposed `HaluEval/dialogue` dual-pass items, cold-recomputes all 90 archived raw `.npy` pairs in float64 (`max_abs_recompute_diff <= 1e-12`), enforces `label_access_count=0`, and publishes hashed static and online feature views with explicit `target_model="not_applicable_no_model_load"`.

`Exp9811` advances FR-11 continuous self-learning in Victris from `v29_exp9798` to `v30_exp9811` without modifying older Victris modules, integrating `SCRC` (`2512.12844`), `OCPQ` (`2608.07139`), `TECP` (`2509.00461`), and 30-generation Conformal Elo under the external 1000 ms reply budget gate only.

## Phase 2 — Dialogue Prospective Static & Transfer Heads (SCRC-Fixed), Shifted Continuous Self-Learning, and Sealed Dialogue `TEST300` Audit (Exp9812–Exp9814)

`Exp9812` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `HaluEval/dialogue` `TRAIN450/CAL150`, eliminating V828's symmetric-residual `0/300` dead-zone via `Exp9804`'s `accept_lte=0.1`/`reject_gte=0.9` rule plus `SCRC` (`2512.12844`) `CAL150` certification, sealing 8 dialogue-fit arms and 2 frozen V828 general cross-dataset transfer arms alongside non-interfering `TECP`/`EPR`/`HalluField` diagnostics.

`Exp9813` tests FR-11 continuous self-learning under genuine prevalence and grounding shift (`V828 HaluEval/general prior -> HaluEval/dialogue STREAM450`, 15 delayed blocks of 30) with local helper isolation, real fresh-subprocess E2E-020 exit-73 crash recovery (`0.0` resume diff), and non-interfering V829 (`SCRC`/`OCPQ`/`TECP`/`CAP`) + V828–V825 shadows.

`Exp9814` authenticates `Exp9812` and `Exp9813` prediction seals before opening `Exp9804`'s `HaluEval/dialogue` `TEST300` labels once (`N=300`, 10,000 paired bootstrap draws, `seed=9804`, `tail=0.025`), testing `GAP-ORACLE-DISTINCT`, cross-dataset transfer (`general -> dialogue`), shifted self-learning, `SCRC` (`2512.12844`), `2606.29054` CRC feasibility phase diagram, length-tertile slices, and all 300 per-unit rows.

## Phase 3 — Native `flash_attn=True` Dialogue Complete-Service Cost and Pure-Rust Dialogue + SCRC Parity (Exp9815–Exp9816)

`Exp9815` benchmarks 3 fresh GPU1 processes on the first 100 sealed `HaluEval/dialogue` `TEST300` items (600 live forwards, `0.0` drift, `100%` native parity, full `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, profiled `phase_timings_s`), measures V829 guard and adaptation overhead, computes Amdahl ceilings, and maps updated 2026 external hardware/solver leads.

`Exp9816` implements zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9816.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all 900 admitted dialogue items across `localized_contrastive_energy`, `kan_tsl_energy`, `frozen_general_localized_transfer`, and `SCRC` (`2512.12844`) thresholds (`<=1e-12` float64 parity, `100%` decision agreement, zero label access), reporting Python-vs-Rust latency descriptively.

## Phase 4 — Fast-Profiled `HaluEval/qa` Cohort Authority, Complete 3-Shard `L_pad=512` QA Logit Collection, and Unconditional V829 Capstone (Exp9817–Exp9821)

`Exp9817` seals 900 completely unexposed, knowledge-grounded, 50/50-balanced `HaluEval/qa` items (`<=512` Qwen3.8-27B tokens, zero ID/12-word-shingle overlap, `TRAIN450/CAL150/TEST300` sealed before label derivation, explicit tokenizer-metadata `target_model`) using a fast-profiled streaming exposure scan to resolve V828 retro bottleneck #1.

`Exp9818`, `Exp9819`, and `Exp9820` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three `HaluEval/qa` shards (`0:300`, `300:600`, `600:900`; 600 live GPU1 forwards and 30 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, profiled phase timings and GPU telemetry), preparing a third unexposed grounded corpus for zero-GPU auditing in V830.

`Exp9821` unconditionally reconciles all 13 V829 outcomes (`Exp9809`–`Exp9821`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V828 lineage read-only with rollover-safe authentication, explicitly asserts `milestone == "2026.12.829"`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V830.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 10-arm fitting + SCRC sweep, 10,000-draw bootstrap, real E2E-020 exit-73 recovery, Rust `cargo build --release`/`test`/`clippy`, and fast-profiled `HaluEval/qa` cohort sealing. |
| Private disk | At least 12 GiB free for 90 fresh `HaluEval/qa` raw dual-pass `.npy` logit pairs, hashed sidecars, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9815` dialogue service cost and `Exp9818`–`Exp9820` `HaluEval/qa` Shards A/B/C) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`), logging `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection="single_gpu_leased_gpu1"`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9815`, `Exp9818`–`Exp9820`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9811` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2606.25313` 1M p-bit 18-FPGA, `2512.12850` KANELÉ, `2512.18921`, `2604.03345`, `2509.05937`, `2611.33527` Casper, Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, emits explicit `target_model` provenance, monotonic `phase_timings_s`, and `runner_identity` (plus `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection` on GPU tasks), checks `adversarial_verify.py --json` via `verifier_check` (`max_severity==0`), and records required field `health_run`.

`Exp9809` uses Claude Opus (`max_turns=100`) for read-only contract isolation and six-asset retention. Formulaic 900-item dialogue admission, pure-Rust scorer parity, `HaluEval/qa` cohort sealing, and `HaluEval/qa` Shards A/B/C (`Exp9810`, `Exp9816`, `Exp9817`, `Exp9818`, `Exp9819`, `Exp9820`) use Codex `gpt-6.1-sol`. Victris v30, dialogue prospective static/transfer energy, shifted self-learning, sealed dialogue `TEST300` audit, dialogue native service cost, and capstone reconciliation (`Exp9811`, `Exp9812`, `Exp9813`, `Exp9814`, `Exp9815`, `Exp9821`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9809`, `Exp9811`, and `Exp9821` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9809-contract | None; authenticate own inputs |
| exp9810-dialogue-admission | exp9809-contract.contract_ready_score; exp9809-contract.v828_dialogue_cohort_retained_score; exp9809-contract.v828_all_dialogue_shards_retained_score |
| exp9811-victris-scrc-ocpq-tecp | None; authenticate own inputs |
| exp9812-dialogue-prospective-energy | exp9810-dialogue-admission.dialogue_admission_ready_score; exp9809-contract.static_methods_ready_score; exp9809-contract.v828_general_heads_retained_score |
| exp9813-dialogue-shifted-self-learning | exp9810-dialogue-admission.dialogue_admission_ready_score; exp9809-contract.online_methods_ready_score; exp9809-contract.v828_general_heads_retained_score |
| exp9814-dialogue-decision-audit | exp9810-dialogue-admission.dialogue_admission_ready_score; exp9812-dialogue-prospective-energy.dialogue_static_predictions_ready_score; exp9813-dialogue-shifted-self-learning.dialogue_online_predictions_ready_score |
| exp9815-dialogue-complete-cost | exp9809-contract.v826_runtime_retained_score; exp9812-dialogue-prospective-energy.dialogue_static_predictions_ready_score; exp9813-dialogue-shifted-self-learning.dialogue_online_predictions_ready_score |
| exp9816-dialogue-rust-parity | exp9810-dialogue-admission.dialogue_admission_ready_score; exp9812-dialogue-prospective-energy.dialogue_static_predictions_ready_score |
| exp9817-halueval-qa-cohort-authority | exp9809-contract.contract_ready_score |
| exp9818-qa-logits-a | exp9809-contract.v826_runtime_retained_score; exp9817-halueval-qa-cohort-authority.qa_cohort_authority_ready_score |
| exp9819-qa-logits-b | exp9809-contract.v826_runtime_retained_score; exp9817-halueval-qa-cohort-authority.qa_cohort_authority_ready_score |
| exp9820-qa-logits-c | exp9809-contract.v826_runtime_retained_score; exp9817-halueval-qa-cohort-authority.qa_cohort_authority_ready_score |
| exp9821-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9809 through Exp9821, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9809-contract | results/experiment_9809_v829_contract.json |
| 2 | 1 | exp9810-dialogue-admission | results/experiment_9810_v829_dialogue_admission.json |
| 3 | 1 | exp9811-victris-scrc-ocpq-tecp | results/experiment_9811_v829_victris_scrc_ocpq_tecp.json |
| 4 | 2 | exp9812-dialogue-prospective-energy | results/experiment_9812_v829_dialogue_prospective_energy.json |
| 5 | 2 | exp9813-dialogue-shifted-self-learning | results/experiment_9813_v829_dialogue_shifted_self_learning.json |
| 6 | 2 | exp9814-dialogue-decision-audit | results/experiment_9814_v829_dialogue_decision_audit.json |
| 7 | 3 | exp9815-dialogue-complete-cost | results/experiment_9815_v829_dialogue_complete_cost.json |
| 8 | 3 | exp9816-dialogue-rust-parity | results/experiment_9816_v829_dialogue_rust_parity.json |
| 9 | 4 | exp9817-halueval-qa-cohort-authority | results/experiment_9817_v829_halueval_qa_cohort_authority.json |
| 10 | 4 | exp9818-qa-logits-a | results/experiment_9818_v829_qa_logits_a.json |
| 11 | 4 | exp9819-qa-logits-b | results/experiment_9819_v829_qa_logits_b.json |
| 12 | 4 | exp9820-qa-logits-c | results/experiment_9820_v829_qa_logits_c.json |
| 13 | 4 | exp9821-capstone | results/experiment_9821_v829_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py --strict`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.829
milestone_title: V828 Retained All-3 HaluEval/dialogue Shards & L_pad=512 Runtime, Clean 900-Item Dialogue Admission & Sealed
  TEST300 SCRC-Fixed Localized Contrastive Energy & Cross-Dataset Audit, Shifted Self-Learning, Dialogue Native Service Cost
  & Rust Parity, HaluEval/qa Authority & 3-Shard Logits, and Victris v30
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9809-contract
  title: 'Exp9809: Qualify 13-task V829 contract with read-only historical_contract_inputs.py (V780-V828 isolation) and retain
    Exp9774 runtime, Exp9804 HaluEval/dialogue cohort, all 3 passed dialogue shards (Exp9805-Exp9807), and Exp9799 frozen
    general heads'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9809_v829_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
  - experiment_id: exp9647-contract
    verdict: complete_disqualified_v816_contract
    addressed_by: In V816, Exp9647 (results/experiment_9647_v816_contract.json, sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      passed 7 of 8 gating checks (owned_tests, ruff_check, ruff_format, mypy, spec_coverage, owned_coverage, cold_replay)
      plus replay_authority_ready_score=1, v815_validation_retained_score=1, source_ready_score=1, static_methods_ready_score=1,
      and online_methods_ready_score=1. It failed solely on direct_importers (duration_s=1800.08, exit=-9) because Exp9647
      modified python/carnot/reporting/historical_contract_inputs.py (commit a01e02f166, +26 lines), pulling all 44 older
      historical test files (test_v780_* through test_v815_*) into one -n 4 gating subprocess. Contrast V815 Exp9633, which
      did NOT modify historical_contract_inputs.py, isolated V780-V814 data-driven inside v815-contract-inputs.json, and passed
      all gating checks in 26.7s. Exp9660 explicitly forbids modifying historical_contract_inputs.py or any other pre-existing
      shared Python module, isolates V780-V816 purely in v817-contract-inputs.json + v817_contract_evidence.py (reading history.CAPSTONES[815]
      read-only and authenticating V816 capstone Exp9659 in v817-contract-inputs.json), and runs all 45+ historical test suites
      inside the post-gate 600s non-blocking health_run.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV828 (2026.12.828) executed all 13 tasks cleanly in 205.2 min with zero adversarial flags (results/operational_retro_2026_12_828.json,\
    \ sha256:2fec48009055f2822cbb269ed3acfd11fa4ecd287e83f13b9562139463751bdf).\nPassed V828 assets and retained runtime now\
    \ on disk:\n- Preserved V828 design: openspec/change-proposals/research-roadmap-v828-preserved-20261204.md (sha256:31186b68291243b3705fb980861cb15004f6629734807df3baa41d4cd00f6665)\n\
    - Preserved V828 queue: openspec/change-proposals/research-roadmap-v828-queue-preserved-20261204.yaml (sha256:14bb63d30d7cf51553166b1abdc03be5c48d6e16a2679d494811673941a0c70a)\n\
    - V828 contract inputs: openspec/change-proposals/v828-contract-inputs.json (sha256:5bfefd5f8980c7f116095880f378ff5f7c91bd33d95d920d7360e32020ca0e99)\n\
    - V828 capstone inputs: openspec/change-proposals/v828-capstone-inputs.json (sha256:60ce9e7141bc23298676e0de46d546181d5dbe8a8566341a65a97cfab034ff5c)\n\
    - Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9796 V828 contract: results/experiment_9796_v828_contract.json (sha256:f170b580a3c5659f8e6d286363f652e7bd9d79000fd6fd884d951c5a97f2254a)\n\
    - Exp9797 HaluEval/general admission: results/experiment_9797_v828_halueval_admission.json (sha256:2f89297229a9ea661e05d88ca297049b0c2bda2bb41c01c7a6805e55aa16cc4a)\n\
    - Exp9798 Victris v29: results/experiment_9798_v828_victris_exau_geom_conformal_kan.json (sha256:1e2409268e9ca8935e891b2048c464cf45839a0aa7f532eef5205e7a12498f08)\n\
    - Exp9799 HaluEval/general static heads: results/experiment_9799_v828_prospective_contrastive_energy.json (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d,\
    \ fitted_heads sha256:7b66b8816849ab90675a7888bc5893ae0c230e64d7ee9ad3f1ef18e0b2c63107)\n- Exp9800 shifted self-learning:\
    \ results/experiment_9800_v828_shifted_stream_self_learning.json (sha256:49649af65948e576bb31e456c1556e4755ccbcedcfa7bc409b0b5e4f33f16576)\n\
    - Exp9801 HaluEval/general TEST300 audit (honest null): results/experiment_9801_v828_prospective_decision_audit.json (sha256:d9a03647b237688accbd0da6f7aafea4843a5454d1d6e73e71945de1364bd18b)\n\
    - Exp9802 native service cost: results/experiment_9802_v828_complete_cost.json (sha256:6d33c37eb29faa58e64afd8ee205730783b8448423d888bd457df328e30da8dc)\n\
    - Exp9803 pure-Rust parity: results/experiment_9803_v828_rust_energy_head_parity.json (sha256:db033680f3b32b42b95b2cd3f60166efcfb059336118c6253fdf1a44b5260e60)\n\
    - Exp9804 HaluEval/dialogue cohort: results/experiment_9804_v828_halueval_dialogue_cohort_authority.json (sha256:0197fbdeccca2614899da9be4fdc6c0684eaf26f44c29619ac48aa31544bf341,\
    \ evaluator_labels sha256:0f6323aee9d532a3b6ec1a069ecf6ac94182bb090ea01ab5873081085e8112d2 strictly unopened)\n- Exp9805\
    \ dialogue Shard A: results/experiment_9805_v828_dialogue_logits_a.json (sha256:4fa46e55e7a1af4fd903b068e62f35870436b37e7e53ab1276e8c8b4b4ca4198,\
    \ features sha256:edf2bbf941be5bef039c48a73499baf284f67e0c6c42c290e4f9d99c9793bda2, raw_pairs sha256:44ac40d2a2e57ac629559d7d8797158c11c3bb07e2608e65fa4a8a8de7999a3c)\n\
    - Exp9806 dialogue Shard B: results/experiment_9806_v828_dialogue_logits_b.json (sha256:9e3b77ebe527facbc975cae763b4255e6316642c0565a97c71e70ae96fb854a7,\
    \ features sha256:f6a8332f075f8a9394ffae45558a0132eb5d3341f03fae02ac2fe884e42d807c, raw_pairs sha256:30dc24aa15a7d23f360f402d478ab9b0f6de3d182a44d2241aa60ca0eb1db3a4)\n\
    - Exp9807 dialogue Shard C: results/experiment_9807_v828_dialogue_logits_c.json (sha256:ece0e7b64ea56013b75d5ebd95f813f095df7b24567342843db1a8fbf3d3c60f,\
    \ features sha256:0f04990cfb922c450afdfb988fba9f1cd3964c4b1b67788a99fb3ec1331e4d96, raw_pairs sha256:f5726be7f2ddf25cb88fa2928ada7a448f518f71d6b09c567c9549bf43f48cd8)\n\
    - Exp9808 V828 capstone: results/experiment_9808_v828_capstone.json (sha256:0caa2b08f5f9a054fc5bd40677567214665c5178f41e18ab990be5d307bbc231)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v828_contract_evidence.py and python/carnot/reporting/v828_contract.py\
    \ (READ-ONLY proven read-only pattern with AST import inspection and monotonic phase_timings_s)\n- openspec/change-proposals/v828-contract-inputs.json\n\
    - python/carnot/reporting/historical_contract_inputs.py (READ-ONLY — DO NOT MODIFY THIS FILE)\n- openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and research-roadmap.yaml (activated V829 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\nExp9809:\
    \ Qualify the 13-task V829 (2026.12.829) execution contract, isolate V780-V828 data-driven in openspec/change-proposals/v829-contract-inputs.json\
    \ WITHOUT modifying historical_contract_inputs.py, and directly retain six passed upstream assets (Exp9774 runtime, Exp9804\
    \ HaluEval/dialogue cohort, Exp9805-Exp9807 all 3 dialogue shards, and Exp9799 frozen general heads), saving ~104 minutes\
    \ of duplicate work.\n1. CRITICAL NON-MUTATION RULE: Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any pre-existing shared Python module. Create ONLY new V829-owned files:\n   - python/carnot/reporting/v829_contract_evidence.py\n\
    \   - python/carnot/reporting/v829_contract.py\n   - scripts/experiments/experiment_9809_v829_contract.py\n   - openspec/change-proposals/v829-contract-inputs.json\n\
    \   - tests/python/test_v829_contract_9809.py\n2. Isolate V780-V828 byte-for-byte in openspec/change-proposals/v829-contract-inputs.json.\
    \ Read history.CAPSTONES[815] read-only. Authenticate V828 preserved design/queue, v828-contract-inputs.json, v828-capstone-inputs.json,\
    \ Exp9796-Exp9808, and operational_retro_2026_12_828.json.\n3. Directly authenticate and retain six passed assets:\n \
    \  - v826_runtime_retained_score=1: authenticate Exp9774 JSON (pad512_runtime_ready_score==1, dual_pass_isolation_ready_score==1,\
    \ selected_rung_id==\"gpu1_fa_fp32_nographs_nb512\").\n   - v828_dialogue_cohort_retained_score=1: authenticate Exp9804\
    \ JSON, public_roster, shard_a/b/c, seal, and evaluator_labels.json SHA256 (WITHOUT opening evaluator_labels.json contents!).\n\
    \   - v828_all_dialogue_shards_retained_score=1: authenticate Exp9805 (dialogue_logits_a_ready_score==1, item_count==300),\
    \ Exp9806 (dialogue_logits_b_ready_score==1, item_count==300), and Exp9807 (dialogue_logits_c_ready_score==1, item_count==300),\
    \ plus all three shard_feature_table_reference and raw_pair_manifest_reference SHA256s.\n   - v828_general_heads_retained_score=1:\
    \ authenticate Exp9799 JSON (static_predictions_ready_score==1) and fitted_heads_reference SHA256 for cross-dataset transfer\
    \ and shifted self-learning priors.\n4. Authenticate exact 13-task V829 parity between openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and activated research-roadmap.yaml (Exp9809-Exp9821), rollover-safe against preserved V829 archives, plus immutable\
    \ upstream static/online method authorities.\n5. Verify zero pre-existing importers via Python AST import inspection (never\
    \ filename regex).\n6. Emit explicit target_model=\"not_applicable_no_model_load\" alongside MODEL_SPECS=[] so adversarial_verify.py\
    \ passes with zero warnings or criticals.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness\
    \ scores depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module\
    \ (verified via Python AST import inspection, never filename regex).\n- Run older milestone suites afterward inside a\
    \ time-limited non-blocking health_run (cap 600s). Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false\
    \ in health_run. A health_run never changes a gate, score, or verdict.\n- Wall-clock timing is a reported measurement\
    \ only. Never assert latency in new unit tests (exception: Victris external 1000 ms reply budget).\n- Set gate_policy\
    \ = \"current_milestone_only_v1\" in every readiness artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity\
    \ in every artifact.\n- Check scripts/adversarial_verify.py --json via verifier_check (max_severity == 0, zero warnings/criticals;\
    \ severity=\"info\" alone does not fail).\n\nCONCRETE STEPS:\n1. Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after any command, model load, forward pass, benchmark, or subprocess taking more\
    \ than 30 seconds, and at least every 60 seconds inside long loops so no silence gap reaches 600 seconds. Write any new\
    \ file over 200 lines in <=200-line chunks with a progress message between tool calls. Stop active work by 3300 seconds,\
    \ reserving 1200 seconds for gating checks and 300 seconds for publication within the 4800-second hard cap.\n2. Update\
    \ openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9809-* and SCENARIO-REPORT-9809-* covering gate_policy=current_milestone_only_v1,\
    \ read-only historical_contract_inputs.py, AST importer inspection, six-asset retention, rollover-safe preserved-archive\
    \ lookup, and target_model provenance.\n3. Implement v829_contract_evidence.py, v829_contract.py, experiment_9809_v829_contract.py,\
    \ v829-contract-inputs.json, and test_v829_contract_9809.py in <=200-line chunks.\n4. Run all gating checks on V829-owned\
    \ files: pytest tests/python/test_v829_contract_9809.py with 100.0 percent owned statement coverage (zero exclusions),\
    \ AST zero_preexisting_importers check, ruff check, ruff format --check, strict mypy, scripts/check_spec_coverage.py,\
    \ and independent cold replay.\n5. Run older historical test suites in a 600s non-blocking health_run recorded in health_run\
    \ (affects_gate=false).\n6. Offload bulky tables to hashed sidecars so results/experiment_9809_v829_contract.json stays\
    \ < 10,485,760 bytes. Run scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9809), milestone (2026.12.829), task_id (exp9809-contract),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (829809),\
    \ reproducibility_checksum, MODEL_SPECS ([]), target_model (not_applicable_no_model_load), inference_substrate (cpu_v829_contract_qualification),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_contract\
    \ or complete_disqualified_v829_contract.\n- verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score:\
    \ integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- v815_validation_retained_score: integer 0/1.\n- v819_parity_retained_score:\
    \ integer 0/1.\n- v822_lineage_retained_score: integer 0/1.\n- v823_lineage_retained_score: integer 0/1.\n- v824_lineage_retained_score:\
    \ integer 0/1.\n- v825_lineage_retained_score: integer 0/1.\n- v826_lineage_retained_score: integer 0/1.\n- v826_runtime_retained_score:\
    \ integer 0/1.\n- v827_lineage_retained_score: integer 0/1.\n- v828_lineage_retained_score: integer 0/1.\n- v828_dialogue_cohort_retained_score:\
    \ integer 0/1.\n- v828_all_dialogue_shards_retained_score: integer 0/1.\n- v828_general_heads_retained_score: integer\
    \ 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score: integer 0/1.\n- online_methods_ready_score:\
    \ integer 0/1.\n- historical_contract_inputs_unmodified (true), preserved_v828_reference, retained_exp9774_reference,\
    \ retained_exp9799_reference, retained_exp9804_reference, retained_exp9805_reference, retained_exp9806_reference, retained_exp9807_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9809_v829_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9810-dialogue-admission
  title: 'Exp9810: Admit all 900 unexposed HaluEval/dialogue dual-pass items from retained Shards A/B/C (Exp9805 + Exp9806
    + Exp9807), cold-recompute 90 raw logit pairs (diff<=1e-12), and publish unified static and online views without opening
    labels'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 8
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9810_v829_dialogue_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9809-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9809-contract
    artifact_field: v828_dialogue_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp9809-contract
    artifact_field: v828_all_dialogue_shards_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9788-halueval-admission
    verdict: complete_null_v827_halueval_admission
    addressed_by: In V827, Exp9788 (sha256:44868fdf6b91731c70830bab0bd678aeb948bcce3775747ef5ca1275a9f6593c) admitted all
      900 items and cold-recomputed all 90 archived raw .npy logit pairs with max_abs_recompute_diff=0.0, label_access_count=0,
      100.0 percent coverage (249/249), and passing owned_pytest/ruff/format/mypy/spec/cold_replay. It returned admission_ready_score=0
      solely because candidate.json set MODEL_SPECS=[] without target_model, triggering adversarial_verify WARN METHODOLOGY_MISSING.
      Exp9797 explicitly sets target_model='not_applicable_no_model_load' alongside MODEL_SPECS=[], checks adversarial_verify
      via verifier_check (max_severity==0), and cross-checks 0.0 feature parity against Exp9788.
    retire_if_same_verdict: true
  - experiment_id: exp9779-halueval-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V826, Exp9779 (results/experiment_9779_halueval_admission.json, sha256:4045073b87c388b18074d8ad286cba14d94d97f4c9bfabce2cd43551838145bb)
      blocked solely on exp9776-halueval-logits-a.logits_a_ready_score==0 (caused by halueval_logits_a_9776.py:849 checking
      exit_code==0 on info-only adversarial_verify output), while Shards B (Exp9777) and C (Exp9778) both passed. Exp9788
      consumes Exp9786's clean Shard A (with verifier_check) alongside retained Exp9777 Shard B and Exp9778 Shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9767-halueval-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9767 was pre-emptively skipped because Shards A-C (Exp9764-Exp9766) were gate-blocked by Exp9761.
      V826 Exp9774 closes the L_pad=512 CPU/feature parity wall and Exp9776-Exp9778 collect all 900 dual-pass items.
    retire_if_same_verdict: true
  - experiment_id: exp9741-ragtruth-admission
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9741 was pre-emptively skipped when Exp9739/Exp9740 gate-blocked on Exp9736/Exp9738. V824 closes
      both prerequisites in Exp9748 and Exp9750 and admits all three balanced 100-qid shards (Exp9751-Exp9753).
    retire_if_same_verdict: true
  - experiment_id: exp9717-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9717 was pre-emptively gate-blocked after Exp9714-Exp9716 blocked on Exp9712. Exp9724 closes
      Exp9712's single CPU-alignment residual, unlocking Exp9726-Exp9729.
    retire_if_same_verdict: true
  - experiment_id: exp9705-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9705-logit-admission pre-emptively skipped behind exp9702/exp9703/exp9704 after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 fixes the sporadic L_pad=256 CUDA Graph/fused-cache glitch to unlock Exp9714-Exp9716
      and Exp9717.
    retire_if_same_verdict: true
  - experiment_id: exp9693-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9693-logit-admission was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9702-Exp9704 and exact 900-answer admission
      in Exp9705.
    retire_if_same_verdict: true
  - experiment_id: exp9680-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9680-logit-admission was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9667-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9664-Exp9666/Exp9661. Unblocked in V818 once Exp9674/Exp9676 qualify
      single-pass n_batch=1024 qwen35 runtime and Shards A/B/C complete.
    retire_if_same_verdict: true
  - experiment_id: exp9654-logit-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9641-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9641-logit-admission cascade-skipped after Exp9637 returned logit_runtime_ready_score=0 on qwen35
      serial-vs-chunk128 parity. V816 fixes runtime qualification via Exp9648+Exp9650 so Exp9651-Exp9653 collect all 900 answers
      for Exp9654.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV828 passed Exp9804 (HaluEval/dialogue 900-item unexposed cohort authority, max_total_tokens=282 <= 512,\
    \ 50/50 balanced polarity, labels strictly unopened) and all three deterministic GPU1 L_pad=512 shards: Exp9805 (Shard\
    \ A 0:300), Exp9806 (Shard B 300:600), and Exp9807 (Shard C 600:900), totaling 1,800 live GPU1 forwards and 90 SHA256-verified\
    \ raw dual-pass .npy pairs with 0.0 spot-check error and zero label access. Exp9809 retains all of them. Exp9810 performs\
    \ zero-GPU deterministic admission and cold float64 recomputation across all 90 raw pairs.\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/halueval_admission_9797.py (READ-ONLY proven V828 admission pattern with target_model provenance\
    \ and verifier_check)\n- results/experiment_9804_v828_halueval_dialogue_cohort_authority.json\n- results/experiment_9805_v828_dialogue_logits_a.json,\
    \ results/experiment_9806_v828_dialogue_logits_b.json, results/experiment_9807_v828_dialogue_logits_c.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9810: Deterministically admit all 900 HaluEval/dialogue dual-pass items without opening evaluator labels.\n\
    1. Create ONLY new V829-owned files:\n   - python/carnot/reporting/dialogue_admission_9810.py\n   - scripts/experiments/experiment_9810_v829_dialogue_admission.py\n\
    \   - tests/python/test_dialogue_admission_9810.py\n2. Authenticate Exp9809, Exp9804 (public_roster, shard_a/b/c, seal),\
    \ and Exp9805/Exp9806/Exp9807 (feature tables and raw pair manifests). Never open evaluator_labels.json (label_access_count\
    \ == 0).\n3. Verify complete 900-item disjoint coverage across TRAIN450, CAL150, and TEST300, identical qualified_runtime_config_pad512\
    \ across all 3 shards, and finite float64 values for every localized_contrastive_energy and probability_length_rich feature\
    \ defined in Exp9804 preregistered_protocol.\n4. Cold-recompute all 90 archived float32 conditional/unconditional .npy\
    \ logit pairs directly in float64 (M_t, D_t, E_tok_t, nll_t, entropy_t, contextual deltas) and assert max_abs_recompute_diff\
    \ <= 1e-12.\n5. Publish hashed unified views:\n   - static_feature_view_reference (all 900 items with role tags TRAIN450/CAL150/TEST300,\
    \ zero labels)\n   - online_stream_view_reference (TRAIN450 ordered by answer_token_count then selection_order into 15\
    \ blocks of 30, plus CAL150 and TEST300 feature-only views per Exp9804 online protocol).\n6. Emit explicit target_model=\"\
    not_applicable_no_model_load\" alongside MODEL_SPECS=[] and check adversarial_verify.py --json via verifier_check (max_severity==0).\n\
    \nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created\
    \ or changed in this task plus every existing test importing a changed module (verified via Python AST import inspection,\
    \ never filename regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s).\
    \ Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes\
    \ a gate, score, or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests\
    \ (exception: Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness\
    \ artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9810-* and SCENARIO-REPORT-9810-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement dialogue_admission_9810.py, experiment_9810_v829_dialogue_admission.py, and test_dialogue_admission_9810.py\
    \ in <=200-line chunks.\n4. Run gating checks on V829-owned files: pytest tests/python/test_dialogue_admission_9810.py\
    \ with 100.0 percent owned statement coverage, AST zero_preexisting_importers, ruff check, ruff format --check, strict\
    \ mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older test suites in a bounded non-blocking\
    \ health_run (cap 120s-600s, affects_gate=false).\n6. Validate results/experiment_9810_v829_dialogue_admission.json (<\
    \ 10 MB via hashed sidecars) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9810), milestone (2026.12.829), task_id (exp9810-dialogue-admission),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (829810),\
    \ reproducibility_checksum, MODEL_SPECS ([]), target_model (not_applicable_no_model_load), inference_substrate (cpu_dialogue_admission_v829),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_dialogue_admission\
    \ or complete_null_v829_dialogue_admission.\n- verdict_class: positive | null | blocked | disqualified | partial.\n- dialogue_admission_ready_score:\
    \ integer 0/1.\n- admitted_question_count (900), admitted_response_count (900), designated_raw_pair_count (90), max_abs_recompute_diff,\
    \ label_access_count (0), static_feature_view_reference, online_stream_view_reference, qualified_runtime_config_pad512,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9810_v829_dialogue_admission.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9811-victris-scrc-ocpq-tecp
  title: 'Exp9811: Advance Victris continuous self-learning (FR-11) to v30_exp9811 with Selective Conformal Risk Control (SCRC,
    2512.12844), Online Conformal Prediction Beyond Feedback (OCPQ, 2608.07139), Token-Entropy Conformal Prediction (TECP,
    2509.00461), and 30-Gen Conformal Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9811_v829_victris_scrc_ocpq_tecp.json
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
  prompt: "CONTEXT:\nIn V828, Exp9798 advanced Victris continuous self-learning (FR-11) to v29_exp9798 cleanly offline (victris_v29_ready_score=1,\
    \ verdict_class=null because external arena-sim is absent, max_tick_ms=1.532 <= 1000 ms, 100 percent owned coverage).\
    \ V829 advances Victris to v30_exp9811 by integrating three verified 2025-2026 conformal self-learning methods from research-references.md\
    \ without modifying any older Victris file.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/exau_geom_conformal_kan_9798.py\
    \ (READ-ONLY — DO NOT MODIFY THIS FILE)\n- results/experiment_9798_v828_victris_exau_geom_conformal_kan.json\n- research-references.md\
    \ (V829 section: 2512.12844 SCRC, 2608.07139 OCPQ, 2509.00461 TECP)\n- openspec/capabilities/victris/spec.md (or relevant\
    \ Victris spec)\n\nTASK:\nExp9811: Advance Victris continuous self-learning (FR-11) to v30_exp9811 with SCRC (2512.12844),\
    \ OCPQ (2608.07139), TECP (2509.00461), and 30-generation Conformal Elo (v1_exp9258..v30_exp9811).\n1. CRITICAL NON-MUTATION\
    \ RULE: Do NOT modify any pre-existing Victris module. Create ONLY new V829-owned files:\n   - python/carnot/victris/scrc_ocpq_tecp_9811.py\n\
    \   - scripts/experiments/experiment_9811_v829_victris_scrc_ocpq_tecp.py\n   - tests/python/test_victris_scrc_ocpq_tecp_9811.py\n\
    2. Implement three mathematically grounded, deterministic, self-contained guards:\n   - SCRC (arXiv:2512.12844): two-stage\
    \ inductive selective conformal risk control (Stage 1 selects confident actions and abstains on uncertain states; Stage\
    \ 2 computes finite-sample selective risk control bounds strictly on the selected subset, fixing symmetric-residual dead-zones).\n\
    \   - OCPQ (arXiv:2608.07139): partial-monitoring online conformal controller choosing between deploying a decision/abstention\
    \ or actively querying the oracle label under a declared query budget with empirical coverage and query-rate tracking.\n\
    \   - TECP (arXiv:2509.00461): token/action-entropy split conformal guard providing finite-sample coverage bounds from\
    \ policy entropy.\n3. Combine all three guards with legal energy fallback into policy v30_exp9811, evaluate all 30 archived\
    \ generations (v1_exp9258..v30_exp9811) with independent calibration/evaluation Conformal Elo intervals, and assert only\
    \ the external Victris 1000 ms reply budget (max_tick_ms <= 1000.0; never assert tighter internal latency thresholds).\n\
    4. Check whether external arena-sim is installed. When absent, record arena_sim_installed=false, heldout_matches_played=0,\
    \ arena_strength_established=false, victris_v30_ready_score=1, honest_verdict=\"complete_null_victris_v30_scrc_ocpq_tecp\"\
    , verdict_class=\"null\" (never claim live arena strength offline).\n5. Emit explicit target_model=\"not_applicable_no_model_load\"\
    \ alongside MODEL_SPECS=[] and check adversarial_verify.py --json via verifier_check (max_severity==0).\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s). Record ran,\
    \ passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes a gate, score,\
    \ or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests (exception:\
    \ Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness artifact.\n\
    - Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-VICTRIS-9811-* and SCENARIO-VICTRIS-9811-* to the Victris\
    \ spec.\n3. Implement scrc_ocpq_tecp_9811.py, experiment_9811_v829_victris_scrc_ocpq_tecp.py, and test_victris_scrc_ocpq_tecp_9811.py\
    \ in <=200-line chunks.\n4. Run gating checks on V829-owned files: pytest tests/python/test_victris_scrc_ocpq_tecp_9811.py\
    \ with 100.0 percent owned statement coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff\
    \ format --check, strict mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older Victris suites\
    \ in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n6. Validate results/experiment_9811_v829_victris_scrc_ocpq_tecp.json\
    \ (< 10 MB) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py --strict.\n\
    \nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9811), milestone (2026.12.829), task_id (exp9811-victris-scrc-ocpq-tecp),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (829811),\
    \ reproducibility_checksum, MODEL_SPECS ([]), target_model (not_applicable_no_model_load), inference_substrate (cpu_victris_v30_offline),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_null_victris_v30_scrc_ocpq_tecp\
    \ or complete_positive_victris_v30_scrc_ocpq_tecp (only if live arena-sim matches ran).\n- verdict_class: null | positive\
    \ | blocked | disqualified | partial.\n- victris_v30_ready_score: integer 0/1.\n- max_tick_ms, within_1000ms_budget, arena_sim_installed,\
    \ arena_strength_established, heldout_matches_played, archive_versions (30 entries), scrc_2512_12844, ocpq_2608_07139,\
    \ tecp_2509_00461, conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9811_v829_victris_scrc_ocpq_tecp.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9812-dialogue-prospective-energy
  title: 'Exp9812: Fit and seal 10 prospective calibrated arms on admitted HaluEval/dialogue TRAIN450/CAL150 (fixing V828
    conformal dead-zone with Exp9804 accept_lte=0.1 + SCRC 2512.12844, plus frozen V828 HaluEval/general cross-dataset transfer
    heads and TECP/EPR/HalluField diagnostics) strictly before TEST300 access'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9812_v829_dialogue_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9810-dialogue-admission
    artifact_field: dialogue_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9809-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9809-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9789-prospective-contrastive-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9789 was gate-blocked solely because Exp9788 set admission_ready_score=0 on an omitted target_model
      warning despite 0.0 recompute diff across 90 raw pairs. Exp9797 fixes target_model provenance cleanly, unblocking Exp9799
      on the exact 900-item HaluEval/general admitted view.
    retire_if_same_verdict: true
  - experiment_id: exp9768-prospective-contrastive-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9768 was pre-emptively skipped because Exp9767 was blocked upstream by Exp9761. V826 Exp9774+Exp9776-Exp9779
      supply the admitted 900-item HaluEval/general dual-pass dataset cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9742-prospective-static-energy
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9742 was skipped upstream of Exp9741. V824 unblocks admission via Exp9748 and Exp9750-Exp9754
      so blind TRAIN150/CAL50 prospective raw_energy fitting runs cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9718-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9718 was pre-emptively gate-blocked behind Exp9717/Exp9712. Exp9724 resolves Exp9712's single
      CPU-alignment residual, unlocking Exp9726-Exp9730.
    retire_if_same_verdict: true
  - experiment_id: exp9706-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9706-static-energy pre-emptively skipped behind exp9705-logit-admission after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 resolves L_pad=256 CUDA determinism to unlock Exp9714-Exp9717 and Exp9718.
    retire_if_same_verdict: true
  - experiment_id: exp9694-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9694-static-energy was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9705 admission and Exp9706 five-arm static
      calibrated binary-energy fitting.
    retire_if_same_verdict: true
  - experiment_id: exp9681-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9681-static-energy was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9668-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9667/Exp9661. Unblocked in V818 once Exp9674-Exp9680 admit the
      900-answer single-pass cohort.
    retire_if_same_verdict: true
  - experiment_id: exp9655-static-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9642-static-energy
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9642-static-energy cascade-skipped behind Exp9637's qwen35 parity block. V816 unblocks runtime
      qualification via Exp9648+Exp9650 and full cohort admission in Exp9654 before Exp9655 runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV828 forensic audit of Exp9799/Exp9801 on open-domain HaluEval/general surfaced two key lessons:\n(1)\
    \ Symmetric regression conformal residuals |y - p| at q90 yielded conformal_radius = 0.745..0.844, so requiring p + conformal_radius\
    \ < 0.5 forced abstain = 300/300 (accepted_count = 0) across ALL 8 static arms — a mathematical dead-zone.\n(2) On open-domain\
    \ HaluEval/general (no grounding passage, only 44/300 errors), linear localized_contrastive_energy beat probability_length_rich\
    \ on short (+7.45pp) and medium (+9.42pp) responses but dropped on long responses, while nonlinear kan_tsl_energy (+5.76pp)\
    \ and svgp_kan_energy (+6.04pp) resisted long-response collapse and combined_rich reached 0.5973.\nNow we have HaluEval/dialogue\
    \ (Exp9804-Exp9807, admitted by Exp9810): 900 knowledge-grounded items (explicit Knowledge + Dialogue context vs unconditional\
    \ response) with 50/50 balanced polarity (~150 errors in TEST300, 3.4x higher power) and Exp9804's preregistered protocol.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prospective_contrastive_energy_9799.py (READ-ONLY — do NOT copy\
    \ its broken p+r<0.5 dead-zone!)\n- results/experiment_9804_v828_halueval_dialogue_cohort_authority.json (READ preregistered_protocol\
    \ carefully!)\n- results/experiment_9810_v829_dialogue_admission.json\n- results/experiment_9799_v828_prospective_contrastive_energy.json\
    \ (frozen V828 HaluEval/general fitted_heads_reference for cross-dataset transfer)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9812: Fulfill the Energy-Based Calibrated-Decision Training Floor strictly on HaluEval/dialogue TRAIN450/CAL150\
    \ (test300_labels_accessed=false, test_label_access_count=0), fixing V828's calibration dead-zone and sealing 10 prospective\
    \ arms before TEST300 label access.\n1. Create ONLY new V829-owned files:\n   - python/carnot/reporting/dialogue_prospective_energy_9812.py\n\
    \   - scripts/experiments/experiment_9812_v829_dialogue_prospective_energy.py\n   - tests/python/test_dialogue_prospective_energy_9812.py\n\
    2. Strictly enforce label isolation: decode ONLY TRAIN450 (450 items) and CAL150 (150 items) labels from Exp9804's evaluator_labels.json\
    \ (label_access_count == 600; assert test300_labels_accessed == False and zero TEST300 IDs in label_access_item_ids).\n\
    3. Fit 8 dialogue arms strictly on TRAIN450 with Exp9804's preregistered L-BFGS-B objective (mean binary logloss + 0.005*sum(nonintercept\
    \ theta**2), TRAIN mean/std ddof=0 standardization) and calibrate temperature T in [0.5, 1.0, 2.0, 4.0] strictly on CAL150\
    \ by minimum logloss (ascending tie-break):\n   - localized_contrastive_energy (primary, 16 preregistered energy features)\n\
    \   - probability_length_rich (fair control, 14 preregistered probability/length features)\n   - energy_donor (negative\
    \ control: deterministic seed=9804 label permutation on TRAIN450)\n   - legacy_raw_energy (4-feature ablation)\n   - combined_rich\
    \ (union of energy + probability features)\n   - prevalence (intercept-only baseline)\n   - kan_tsl_energy (1D cubic B-spline\
    \ KAN Temperature-Scaled Loss, arXiv:2503.01195, over localized_contrastive_energy logit)\n   - svgp_kan_energy (sparse\
    \ variational GP / RBF-KAN head, arXiv:2512.05306, over localized_contrastive_energy features)\n4. Add 2 zero-dialogue-label\
    \ cross-dataset transfer arms directly from retained V828 Exp9799 fitted_heads.json (per Exp9804 cross_dataset_transfer\
    \ protocol):\n   - frozen_general_localized_transfer (V828 Exp9799 localized_contrastive_energy transform, weights, bias,\
    \ and temperature applied unchanged to dialogue features)\n   - frozen_general_combined_transfer (V828 Exp9799 combined_rich\
    \ transform, weights, bias, and temperature applied unchanged to dialogue features)\n5. FIX V828'S CALIBRATION DEAD-ZONE:\n\
    \   - Primary decision rule (per Exp9804 calibration protocol): accept iff calibrated p <= 0.1, reject iff p >= 0.9, else\
    \ abstain. NEVER use symmetric |y-p| p+r<0.5!\n   - Secondary two-stage Selective Conformal Risk Control (SCRC, arXiv:2512.12844,\
    \ matching Exp9804 cross_dataset_transfer.certification): strictly on CAL150, sweep threshold grid j/100 (j=0..100), compute\
    \ empirical accepted risk and Hoeffding upper bound min(1, empirical_risk + sqrt(log(101/0.05)/(2*n_accepted))) for target\
    \ risks alpha in [0.1, 0.2, 0.4] (empty accepted set uncertifiable), and seal each arm's SCRC threshold per target alpha\
    \ in fitted_heads.json!\n6. Compute non-interfering TRAIN450/CAL150 diagnostics (never altering primary heads or seals):\
    \ TECP (2509.00461) entropy split-conformal coverage, EPR (2509.04492) token-level entropy production rate proxy from\
    \ admitted features, HalluField (2509.10753) energy/entropy trajectory contrast, and 2611.02856 KAN-vs-linear parameter\
    \ efficiency summary.\n7. Export exact float64 fitted_heads_reference (all 10 arms + SCRC thresholds), full_prediction_reference\
    \ (900 items), test_prediction_reference (300 items), and cryptographic prediction_seal_reference for Exp9814 and Exp9816.\
    \ Emit explicit target_model=\"not_applicable_no_model_load\".\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Run older milestone suites afterward\
    \ inside a time-limited non-blocking health_run (cap 600s). Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false\
    \ in health_run. A health_run never changes a gate, score, or verdict.\n- Wall-clock timing is a reported measurement\
    \ only. Never assert latency in new unit tests (exception: Victris external 1000 ms reply budget).\n- Set gate_policy\
    \ = \"current_milestone_only_v1\" in every readiness artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity\
    \ in every artifact.\n- Check scripts/adversarial_verify.py --json via verifier_check (max_severity == 0, zero warnings/criticals;\
    \ severity=\"info\" alone does not fail).\n\nCONCRETE STEPS:\n1. Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after any command, model load, forward pass, benchmark, or subprocess taking more\
    \ than 30 seconds, and at least every 60 seconds inside long loops so no silence gap reaches 600 seconds. Write any new\
    \ file over 200 lines in <=200-line chunks with a progress message between tool calls. Stop active work by 3300 seconds,\
    \ reserving 1200 seconds for gating checks and 300 seconds for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9812-*\
    \ and SCENARIO-REPORT-9812-* to openspec/capabilities/research-reporting/spec.md.\n3. Implement dialogue_prospective_energy_9812.py,\
    \ experiment_9812_v829_dialogue_prospective_energy.py, and test_dialogue_prospective_energy_9812.py in <=200-line chunks.\n\
    4. Run gating checks on V829-owned files: pytest tests/python/test_dialogue_prospective_energy_9812.py with 100.0 percent\
    \ owned statement coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff format --check, strict\
    \ mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older static-energy suites in a bounded non-blocking\
    \ health_run (cap 600s, affects_gate=false).\n6. Validate results/experiment_9812_v829_dialogue_prospective_energy.json\
    \ (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9812), milestone (2026.12.829), task_id (exp9812-dialogue-prospective-energy),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (829812),\
    \ reproducibility_checksum, MODEL_SPECS ([]), target_model (not_applicable_no_model_load), inference_substrate (cpu_dialogue_prospective_energy_v829),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_dialogue_prospective_static\
    \ or complete_null_v829_dialogue_prospective_static.\n- verdict_class: positive | null | blocked | disqualified | partial.\n\
    - dialogue_static_predictions_ready_score: integer 0/1.\n- primary_arm (localized_contrastive_energy), label_access_count\
    \ (600), test300_labels_accessed (false), test_label_access_count (0), fitted_heads_reference, full_prediction_reference,\
    \ test_prediction_reference, prediction_seal_reference, train_cal_diagnostics, scrc_cal150_certification_2512_12844, tecp_diagnostic_2509_00461,\
    \ epr_hallufield_diagnostics, kan_vs_linear_summary_2611_02856, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9812_v829_dialogue_prospective_energy.py --date {date}. Do NOT push.\
    \ Do NOT modify scripts/research_conductor.py."
- id: exp9813-dialogue-shifted-self-learning
  title: 'Exp9813: Run cross-domain shifted FR-11 continuous self-learning (V828 HaluEval/general prior -> HaluEval/dialogue
    STREAM450, 15 delayed blocks) with real E2E-020 exit-73 crash recovery and non-interfering V829 (SCRC/OCPQ/TECP/CAP) +
    V828-V825 shadows'
  phase: 2
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9813_v829_dialogue_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9810-dialogue-admission
    artifact_field: dialogue_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9809-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9809-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9790-shifted-stream-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9790 was gate-blocked solely because Exp9788 set admission_ready_score=0 on an omitted target_model
      warning. Exp9797 fixes target_model provenance cleanly, unblocking Exp9800.
    retire_if_same_verdict: true
  - experiment_id: exp9769-shifted-stream-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9769 was pre-emptively skipped because Exp9767 was blocked upstream by Exp9761. V826 Exp9774+Exp9776-Exp9779
      supply the admitted 900-item HaluEval/general dual-pass stream cleanly, and Exp9781 owns its local cohort/decision helpers
      so it never imports Exp9780.
    retire_if_same_verdict: true
  - experiment_id: exp9743-lowdim-delayed-learning
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9743 was skipped upstream of Exp9741. V824 unblocks admission via Exp9748 and Exp9750-Exp9754
      and adds non-interfering 2609.30811/2602.20151/2512.09850/2603.24704 shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9719-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9719 was pre-emptively gate-blocked behind Exp9717/Exp9712. Exp9724 resolves Exp9712's single
      CPU-alignment residual, unlocking Exp9726-Exp9731.
    retire_if_same_verdict: true
  - experiment_id: exp9707-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9707-delayed-learning pre-emptively skipped behind exp9705-logit-admission after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 resolves L_pad=256 CUDA determinism to unlock Exp9714-Exp9717 and Exp9719.
    retire_if_same_verdict: true
  - experiment_id: exp9695-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9695-delayed-learning was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9705 admission and Exp9707 continuous delayed
      self-learning with Continual Calibration (2604.23987), Ledger (2609.06921), and Verify-to-Amplify (2603.03538) shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9682-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9682-delayed-learning was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9669-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9667/Exp9661. Unblocked in V818 once Exp9674-Exp9680 admit the
      900-answer single-pass cohort; adds non-interfering ORCA (2604.01170), Delayed Verification Instability (2606.27409),
      and Conformal Error Attribution shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9656-delayed-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9643-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9643-delayed-learning cascade-skipped behind Exp9637's qwen35 parity block. V816 unblocks runtime
      qualification via Exp9648+Exp9650 and cohort admission in Exp9654 before Exp9656 runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nIn V828, Exp9800 -> Exp9801 proved that low-dimensional continuous self-learning (2-parameter adaptive_scale_bias)\
    \ adapted a frozen RAGTruth prior (40.8% prevalence) to HaluEval/general (14.7% prevalence), cutting TEST300 Brier from\
    \ 0.5927 to 0.1266 (CI95 [+0.4098, +0.5192], accepted_error=0.0769), while adaptive_localized_energy reached AUROC 0.5850\
    \ (+7.27pp over adaptive_probability_length_rich, underpowered with only 44 errors). Now V829 tests the reverse prevalence\
    \ + grounding shift per Exp9804's online protocol: frozen V828 HaluEval/general TRAIN-only prior (18.9% prevalence, open-domain)\
    \ -> HaluEval/dialogue STREAM450 (~50% prevalence, knowledge-grounded dialogue, ~150 TEST300 errors = 3.4x higher power).\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/shifted_stream_self_learning_9800.py (READ-ONLY — proven local\
    \ helper isolation + real E2E-020 exit-73 recovery pattern)\n- results/experiment_9804_v828_halueval_dialogue_cohort_authority.json\
    \ (online protocol)\n- results/experiment_9810_v829_dialogue_admission.json (online_stream_view_reference)\n- results/experiment_9799_v828_prospective_contrastive_energy.json\
    \ (V828 frozen general TRAIN-only prior)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\nExp9813: Execute\
    \ causal cross-domain shifted FR-11 continuous self-learning from V828 HaluEval/general prior to HaluEval/dialogue STREAM450\
    \ strictly before TEST300 label access.\n1. CRITICAL ISOLATION RULE: Own all cohort pins, feature validators, and decision\
    \ helpers locally inside V829-owned files. NEVER import exp9812 (dialogue_prospective_energy_9812.py) or any pre-existing\
    \ shared module for writing. Create ONLY:\n   - python/carnot/reporting/dialogue_shifted_self_learning_9813.py\n   - scripts/experiments/experiment_9813_v829_dialogue_shifted_self_learning.py\n\
    \   - tests/python/test_dialogue_shifted_self_learning_9813.py\n2. Authenticate Exp9809, Exp9804, Exp9810 (online_stream_view_reference),\
    \ and Exp9799 (fitted_heads_reference for frozen V828 general prior). Decode ONLY TRAIN450 (STREAM450) and CAL150 labels\
    \ (test300_labels_accessed == False).\n3. Stream 15 delayed blocks of 30 items ordered by answer_token_count then selection_order\
    \ (per Exp9804 online protocol). For EVERY block: emit sealed pre-feedback predictions for all 30 items BEFORE releasing\
    \ block labels, propose updates strictly from released blocks 0..b, and apply CAL150 non-increasing logloss guard (accept\
    \ iff candidate CAL150 logloss <= current CAL150 logloss; else retain prior).\n4. Evaluate 8 arms across STREAM450 and\
    \ seal endpoint block-15 predictions on TEST300 (accept_lte=0.1, reject_gte=0.9):\n   - adaptive_localized_energy (16-feature\
    \ L2-regularized update from frozen general prior)\n   - adaptive_scale_bias (2-parameter scale+bias recalibration of\
    \ frozen general logit)\n   - adaptive_kan_tsl (low-dim 1D B-spline TSL update over localized energy score)\n   - adaptive_probability_length_rich\
    \ (fair probability/length control)\n   - adaptive_highdim_spline (high-dim spline control)\n   - frozen_general_prior\
    \ (unadapted V828 HaluEval/general prior)\n   - frozen_dialogue_localized (block-0 / static-anchor reference fit strictly\
    \ within permitted stream budget)\n   - frozen_dialogue_probability (matched probability anchor)\n5. Execute real fresh-subprocess\
    \ E2E-020 crash recovery: inject a real os._exit(73) after block 7 durable checkpoint write, resume in a fresh subprocess,\
    \ and assert e2e_020_exit_code == 73, e2e_020_recovery_passed == True, and e2e_020_resume_max_abs_diff == 0.0 across all\
    \ stream and TEST300 predictions.\n6. Log strictly non-interfering diagnostic shadows (assert learner_state_hash_before\
    \ == learner_state_hash_after, affects_predictions=false, affects_updates=false):\n   - V829 shadows: SCRC (2512.12844),\
    \ OCPQ active-query budget (2608.07139), TECP (2509.00461), CAP context-adaptive abstention (2502.06884)\n   - Carried\
    \ V828 (ExAUL/Geometry-CA/Conformalized-KAN), V827 (SHIFT-JEV), V826, and V825 (DASC) shadows.\n7. Export online_prediction_seal_reference,\
    \ stream_predictions_reference, and fitted_online_heads_reference with explicit target_model=\"not_applicable_no_model_load\"\
    .\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created\
    \ or changed in this task plus every existing test importing a changed module (verified via Python AST import inspection,\
    \ never filename regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s).\
    \ Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes\
    \ a gate, score, or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests\
    \ (exception: Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness\
    \ artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9813-* and SCENARIO-REPORT-9813-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement dialogue_shifted_self_learning_9813.py, experiment_9813_v829_dialogue_shifted_self_learning.py, and test_dialogue_shifted_self_learning_9813.py\
    \ in <=200-line chunks.\n4. Run gating checks on V829-owned files: pytest tests/python/test_dialogue_shifted_self_learning_9813.py\
    \ with 100.0 percent owned statement coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff\
    \ format --check, strict mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older online-learning\
    \ suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n6. Validate results/experiment_9813_v829_dialogue_shifted_self_learning.json\
    \ (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9813), milestone (2026.12.829), task_id (exp9813-dialogue-shifted-self-learning),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (829813),\
    \ reproducibility_checksum, MODEL_SPECS ([]), target_model (not_applicable_no_model_load), inference_substrate (cpu_dialogue_shifted_self_learning_v829),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_dialogue_shifted_learning\
    \ or complete_null_v829_dialogue_shifted_learning.\n- verdict_class: positive | null | blocked | disqualified | partial.\n\
    - dialogue_online_predictions_ready_score: integer 0/1.\n- test300_labels_accessed (false), e2e_020_exit_code (73), e2e_020_recovery_passed\
    \ (true), e2e_020_resume_max_abs_diff (0.0), distribution_shift, stream_brier_by_arm, block_acceptance_summary, online_prediction_seal_reference,\
    \ stream_predictions_reference, fitted_online_heads_reference, v829_shadows, v828_shadows, v827_shadows, v826_shadows,\
    \ v825_shadows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9813_v829_dialogue_shifted_self_learning.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9814-dialogue-decision-audit
  title: 'Exp9814: Authenticate Exp9812/Exp9813 seals, open retained Exp9804 HaluEval/dialogue TEST300 labels once (N=300,
    10,000 paired bootstrap draws, seed=9804), audit SCRC-fixed localized_contrastive_energy, cross-dataset transfer (general->dialogue),
    shifted self-learning, and 2606.29054 CRC phase diagram'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9814_v829_dialogue_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9810-dialogue-admission
    artifact_field: dialogue_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9812-dialogue-prospective-energy
    artifact_field: dialogue_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9813-dialogue-shifted-self-learning
    artifact_field: dialogue_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9801-prospective-decision-audit
    verdict: complete_null_v828_decision_audit
    addressed_by: In V828, Exp9801 (sha256:d9a03647b237688accbd0da6f7aafea4843a5454d1d6e73e71945de1364bd18b) ran cleanly on
      open-domain HaluEval/general (no knowledge passage, only 44/300 errors) and exposed a symmetric-residual calibration
      dead-zone (conformal_radius=0.745..0.844 forcing 0/300 accepted on all 8 static arms) plus long-response degradation
      of linear lce (short=0.6716, medium=0.5145, long=0.4695; combined_rich=0.5973; adaptive_scale_bias Brier 0.5927->0.1266).
      Exp9814 audits a NEW completely unexposed knowledge-grounded 50/50-balanced corpus (HaluEval/dialogue, ~150 TEST300
      errors = 3.4x statistical power), eliminates the calibration dead-zone via Exp9804's accept_lte=0.1 + SCRC (2512.12844),
      and adds cross-dataset transfer.
    retire_if_same_verdict: true
  - experiment_id: exp9791-prospective-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9791 was pre-emptively skipped because Exp9789/Exp9790 blocked on Exp9788's missing target_model
      warning. Exp9797-Exp9800 close that defect cleanly, delivering authenticated sealed predictions for the one-shot TEST300
      audit.
    retire_if_same_verdict: true
  - experiment_id: exp9770-prospective-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9770 was pre-emptively skipped because Exp9767-Exp9769 were blocked upstream by Exp9761. V826
      Exp9774+Exp9776-Exp9781 produce all sealed static and online TEST300 predictions cleanly while keeping TEST300 labels
      unopened until Exp9782.
    retire_if_same_verdict: true
  - experiment_id: exp9757-prospective-decision-audit
    verdict: complete_null_v824_decision_audit
    addressed_by: In V824, Exp9757 (sha256:89e391681a0374b6f12be93aa37e9d1e1c9bcb9d9694ecc6e7188ce931f869ad) returned an honest
      null on multi-task RAGTruth TEST100 because Exp9126 global-mean raw_energy reduced to 3 non-constant scalars that averaged
      out localized hallucination spans, Data2txt (82.1%) vs QA/Summary (~24%) base-rate skew created Simpson's paradox, and
      IID STREAM150 had zero drift. V825 seals a fresh unexposed single-domain HaluEval/general TEST300 (300 independent queries,
      3x test power), upgrades to localized tail + context-contrastive energy matched fairly against probability_length_rich,
      and tests FR-11 self-learning under genuine cross-domain shift (V824 RAGTruth prior -> HaluEval/general).
    retire_if_same_verdict: true
  - experiment_id: exp9744-prospective-decision-audit
    verdict: complete_blocked_conductor_skip
    addressed_by: In V823, Exp9744 was skipped upstream of Exp9741-Exp9743. V824 unblocks the full prospective RAGTruth chain
      and adds per-task_type (QA/Data2txt/Summary) audit slices plus 2602.18671/2606.08158/2605.03971 reference leads.
    retire_if_same_verdict: true
  - experiment_id: exp9720-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9720 was pre-emptively gate-blocked behind Exp9717/Exp9712. Exp9724 resolves Exp9712's single
      CPU-alignment residual, unlocking Exp9726-Exp9732.
    retire_if_same_verdict: true
  - experiment_id: exp9708-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9708-decision-audit pre-emptively skipped behind exp9705-logit-admission after Exp9700 returned
      logit_runtime_ready_score=0. Exp9712 resolves L_pad=256 CUDA determinism to unlock Exp9714-Exp9719 and Exp9720.
    retire_if_same_verdict: true
  - experiment_id: exp9696-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9696-decision-audit was cascade-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies
      fixed-length right-padded (L_pad=256) single-pass forwards, unlocking Exp9705 admission and Exp9708 multi-lens decision
      audit.
    retire_if_same_verdict: true
  - experiment_id: exp9683-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9683-decision-audit was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9670-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9667/Exp9661. Unblocked in V818 once Exp9674-Exp9680 admit the
      900-answer single-pass cohort; adds non-interfering ORCA (2604.01170), Delayed Verification Instability (2606.27409),
      Thermodynamic Signatures (2606.19404), and OSCAR/Specification-Guided/CRANE leads.
    retire_if_same_verdict: true
  - experiment_id: exp9657-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9644-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V815, exp9644-decision-audit cascade-skipped behind Exp9637's qwen35 parity block. V816 unblocks runtime
      qualification via Exp9648+Exp9650 and cohort admission in Exp9654 before Exp9657 runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp9812 sealed 10 prospective static/transfer arms on HaluEval/dialogue (fixing V828's symmetric-residual\
    \ 0/300 dead-zone via Exp9804's accept_lte=0.1 + SCRC 2512.12844 certification) and Exp9813 sealed 8 shifted-stream online\
    \ arms (V828 general prior -> dialogue STREAM450), both strictly before TEST300 label access. Exp9814 authenticates both\
    \ prediction seals BEFORE opening Exp9804's HaluEval/dialogue TEST300 labels ONCE for an unbiased, paired bootstrap evaluation\
    \ of GAP-ORACLE-DISTINCT, cross-dataset transfer, and shifted continuous self-learning.\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/prospective_decision_audit_9801.py (READ-ONLY — proven seal-before-open timestamp audit and\
    \ shared paired bootstrap pattern)\n- results/experiment_9804_v828_halueval_dialogue_cohort_authority.json (preregistered_protocol)\n\
    - results/experiment_9810_v829_dialogue_admission.json\n- results/experiment_9812_v829_dialogue_prospective_energy.json\n\
    - results/experiment_9813_v829_dialogue_shifted_self_learning.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9814: Perform the one-shot sealed HaluEval/dialogue TEST300 scientific audit (N=300, 10,000 paired bootstrap\
    \ draws, seed=9804, tail=0.025).\n1. Create ONLY new V829-owned files:\n   - python/carnot/reporting/dialogue_decision_audit_9814.py\n\
    \   - scripts/experiments/experiment_9814_v829_dialogue_decision_audit.py\n   - tests/python/test_dialogue_decision_audit_9814.py\n\
    2. Authenticate Exp9810 admission, Exp9812 prediction_seal_reference, and Exp9813 online_prediction_seal_reference FIRST\
    \ and record authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns (seals_authenticated_before_label_open\
    \ == True, test300_label_open_count == 1). Zero fitting, hyperparameter tuning, or threshold selection on TEST300.\n3.\
    \ Draw 10,000 shared paired bootstrap samples over independent TEST300 dialogue queries (seed=9804, quantiles=[0.025,\
    \ 0.975], redraw single-class draws per Exp9804 protocol, hash shared_draws_checksum) and evaluate:\n   - Static arms\
    \ (all 10 arms from Exp9812): AUROC, Brier, accepted_count, accepted_error (undefined/fail if accepted_count==0), reject_count,\
    \ decision_counts.\n   - Pre-registered paired static contrasts: localized_contrastive_energy vs probability_length_rich\
    \ (fair primary) and energy_donor, plus secondary contrasts vs legacy_raw_energy, combined_rich, prevalence, kan_tsl_energy,\
    \ and svgp_kan_energy.\n   - Cross-dataset transfer contrasts (per Exp9804 cross_dataset_transfer protocol): frozen_general_localized_transfer\
    \ & frozen_general_combined_transfer vs dialogue-fit heads on identical TEST300 draws, honestly reporting transfer risk\
    \ violations without claiming target certification.\n   - Shifted online contrasts (Exp9813 endpoint block 15): adaptive_localized_energy,\
    \ adaptive_scale_bias, adaptive_kan_tsl vs frozen_general_prior and adaptive_probability_length_rich.\n4. Set scientific\
    \ scores strictly by pre-registered rules (zero post-hoc softening):\n   - prospective_energy_increment_score = 1 iff\
    \ localized_contrastive_energy beats BOTH probability_length_rich and energy_donor with AUROC lower CI95 > 0, Brier-gain\
    \ lower CI95 > 0, accepted_count > 0, and accepted_error <= control accepted_error.\n   - independent_generalization_score\
    \ = 1 iff prospective_energy_increment_score == 1 AND localized_contrastive_energy beats prevalence (Brier-gain CI95 >\
    \ 0) on unexposed TEST300.\n   - shifted_learning_signal_score = 1 iff at least one prespecified adaptive energy arm beats\
    \ BOTH frozen_general_prior and adaptive_probability_length_rich with AUROC lower CI95 > 0 and Brier-gain lower CI95 >\
    \ 0 (and accepted_count > 0).\n   - If any scientific score is 0, report honest_verdict=\"complete_null_v829_dialogue_decision_audit\"\
    \ and verdict_class=\"null\" (or \"positive\" ONLY if independent_generalization_score==1 or shifted_learning_signal_score==1\
    \ AND audit_complete_score==1).\n5. Compute descriptive-only (affects_gate=false) diagnostics:\n   - SCRC (2512.12844)\
    \ TEST300 selective risk evaluation at sealed CAL150 thresholds for alpha in [0.1, 0.2, 0.4]\n   - 2606.29054 CRC feasibility\
    \ phase diagram (Hoeffding, Empirical Bernstein, Betting e-CRC, minimum abstention floor)\n   - Length-tertile slices\
    \ (short/medium/long by response_tokens)\n   - V829-V825 shadow summaries and deferred reference leads (EPR 2509.04492,\
    \ HalluField 2509.10753, Fes 2606.19404, DCF, Effective Rank, Shapley NEAR, DiffuTruth, sAwMIL, CLIFT, LYNX, CPR).\n6.\
    \ Emit all 300 per-unit rows in per_unit_rows and rows, explicit target_model=\"not_applicable_no_model_load\", and pass\
    \ adversarial_verify.py --json (max_severity==0) and verdict_row_consistency_lint.py --strict.\n\nVALIDATION GATE POLICY\
    \ (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed in this\
    \ task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s). Record ran,\
    \ passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes a gate, score,\
    \ or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests (exception:\
    \ Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness artifact.\n\
    - Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9814-* and SCENARIO-REPORT-9814-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement dialogue_decision_audit_9814.py, experiment_9814_v829_dialogue_decision_audit.py, and test_dialogue_decision_audit_9814.py\
    \ in <=200-line chunks.\n4. Run gating checks on V829-owned files: pytest tests/python/test_dialogue_decision_audit_9814.py\
    \ with 100.0 percent owned statement coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff\
    \ format --check, strict mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older audit suites\
    \ in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n6. Validate results/experiment_9814_v829_dialogue_decision_audit.json\
    \ (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9814), milestone (2026.12.829), task_id (exp9814-dialogue-decision-audit),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (9804), reproducibility_checksum,\
    \ MODEL_SPECS ([]), target_model (not_applicable_no_model_load), inference_substrate (cpu_dialogue_decision_audit_v829),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_dialogue_decision_audit\
    \ or complete_null_v829_dialogue_decision_audit.\n- verdict_class: positive | null | blocked | disqualified | partial.\n\
    - dialogue_audit_complete_score: integer 0/1.\n- independent_generalization_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- seals_authenticated_before_label_open (true), test300_label_open_count\
    \ (1), test_sample_size (300), bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts, cross_dataset_transfer_summary,\
    \ online_arm_metrics, online_bootstrap_contrasts, scrc_test300_summary_2512_12844, crc_feasibility_phase_2606_29054, length_tertile_slices,\
    \ v829_shadows_summary, deferred_reference_leads, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9814_v829_dialogue_decision_audit.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9815-dialogue-complete-cost
  title: 'Exp9815: Benchmark native flash_attn=True L_pad=512 complete-service cost on HaluEval/dialogue across 3 fresh GPU1
    processes (100 sealed TEST300 items, 0.0 drift, 100 percent native-head parity), measure V829 SCRC/OCPQ/TECP guard overhead,
    and map external hardware/solver leads'
  phase: 3
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 22
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9815_v829_dialogue_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: &id001
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9809-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9812-dialogue-prospective-energy
    artifact_field: dialogue_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9813-dialogue-shifted-self-learning
    artifact_field: dialogue_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9792-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9792 was pre-emptively skipped because Exp9789/Exp9790 blocked on Exp9788's omitted target_model
      warning. Exp9797-Exp9800 unlock native Exp9799/Exp9800 flash_attn=True heads cleanly so Exp9802 closes service_cost_ready_score=1.
    retire_if_same_verdict: true
  - experiment_id: exp9771-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V825, Exp9771 was pre-emptively skipped because Exp9761 returned pad512_runtime_ready_score=0 and Exp9768-Exp9769
      were blocked upstream. V826 Exp9774+Exp9780-Exp9781 supply native flash_attn=True heads so Exp9783 closes V824 Exp9758's
      cross-kernel mismatch cleanly with 100% expected-probability parity.
    retire_if_same_verdict: true
  - experiment_id: exp9758-complete-cost
    verdict: complete_null_v824_complete_cost
    addressed_by: In V824, Exp9758 (sha256:ac48dd3cf64f9910e07ccc14b9137b15abc6d24a3e66a3040e2f9a6e2cdee281, zero adversarial
      flags) achieved max_cross_process_prob_diff=0.0 across all 3,960 rows (0/1980 glitches across 3 fresh processes), failing
      service_cost_ready_score=0 solely because it compared flash_attn=True GPU1 outputs against V822 Exp9730/Exp9731 flash_attn=False
      GPU0 frozen expected probabilities (183/1980 within 1e-6). Exp9771 measures complete end-to-end service cost across
      3 fresh processes on V825's OWN flash_attn=True L_pad=512-native heads (Exp9768/Exp9769), closing both 0.0 cross-process
      drift AND 100 percent exact expected-probability match (service_cost_ready_score=1) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9745-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V823, Exp9745 gate-blocked on Exp9736. V824 qualifies Exp9748's 0-mismatch runtime (flash_attn=True single-pass
      or consensus_3of7) so Exp9758 repairs V822 Exp9733 cleanly with 0.0 cross-process drift and zero SUBSTRATE_CLASS_MISMATCH
      flags.
    retire_if_same_verdict: true
  - experiment_id: exp9733-complete-cost
    verdict: complete_blocked_complete_cost
    addressed_by: In V822, Exp9733 (sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d) failed 32/1980
      warm_uncached GPU0 forwards (every failure in 1 of 3 processes) and tripped SUBSTRATE_CLASS_MISMATCH by emitting complete_blocked_complete_cost
      after live GPU execution. Exp9745 runs on Exp9736's 0/200-verified deterministic runtime with 3/3 cross-process bit-exact
      checks and never emits blocked_* after live GPU runs.
    retire_if_same_verdict: true
  - experiment_id: exp9721-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9721 (results/experiment_9721_complete_cost.json, sha256:d83348943097263577befafa0f05e5393466cc6d1edc3e1525fbdc5e51d1a160)
      gate-blocked behind exp9712-logit-runtime.logit_runtime_ready_score==0. Exp9724 resolves Exp9712's single CPU-alignment
      residual, unblocking Exp9733.
    retire_if_same_verdict: true
  - experiment_id: exp9709-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9709-complete-cost (results/experiment_9709_complete_cost.json, sha256:f107abf25cca016a29e9e147f1721807a53ab4ef6ac6ad1df4ec5168484da1e3)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 resolves determinism via a 5-rung 20-repeat canary and isolated CPU reference before unlocking Exp9721.
    retire_if_same_verdict: true
  - experiment_id: exp9697-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9697-complete-cost was gate-blocked behind exp9689-logit-runtime. V820 Exp9700 qualifies fixed-length
      right-padded (L_pad=256) single-pass forwards (~0.65s/answer), unlocking Exp9709 complete raw-text and durable adaptation
      timing.
    retire_if_same_verdict: true
  - experiment_id: exp9684-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9684-complete-cost was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9671-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. Unblocked in V818 once Exp9674/Exp9676 qualify single-pass
      unchunked n_batch=1024 qwen35 runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9658-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9645-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9645-complete-cost (sha256:9b2b56e3d5ee3ec9134ee40017dc72e8ad7b0c4d1e2dd45bd735fe6e391fa3f4)
      failed conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      V816 resolves runtime qualification via Exp9648+Exp9650 before Exp9658 runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nIn V828, Exp9802 closed native flash_attn=True L_pad=512 complete-service cost on HaluEval/general cleanly\
    \ (service_cost_ready_score=1, max_cross_process_prob_diff=0.0, exact_expected_match_rate=1.0, Amdahl frozen LLM ceiling\
    \ 4.61x, statistics+heads ceiling 1.27x). V828 operational retro recommended fine-grained monotonic phase timings plus\
    \ experiment-linked gpu_telemetry and explicit runner_selection on every GPU task. Exp9815 executes the native service-cost\
    \ and cross-process parity benchmark on HaluEval/dialogue with V829's SCRC/OCPQ/TECP guards and updated 2026 external\
    \ hardware leads.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/complete_cost_9802.py (READ-ONLY proven V828\
    \ native complete-cost pattern)\n- results/experiment_9774_v826_pad512_runtime_determinism.json (retained GPU1 runtime\
    \ config)\n- results/experiment_9812_v829_dialogue_prospective_energy.json and results/experiment_9813_v829_dialogue_shifted_self_learning.json\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\nExp9815: Benchmark complete native flash_attn=True L_pad=512\
    \ dialogue service cost across 3 fresh GPU1 processes and map external hardware/solver leads.\n1. Create ONLY new V829-owned\
    \ files:\n   - python/carnot/reporting/dialogue_complete_cost_9815.py\n   - scripts/experiments/experiment_9815_v829_dialogue_complete_cost.py\n\
    \   - tests/python/test_dialogue_complete_cost_9815.py\n2. Under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1, retained\
    \ Exp9774 gpu1_fa_fp32_nographs_nb512 config, generated_tokens=0, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    ), run 3 sequential fresh Python worker processes on the first 100 sealed HaluEval/dialogue TEST300 items (200 live teacher-forced\
    \ forwards per process = 600 live forwards total; zero label access).\n3. Score every item with V829's own JSON-exported\
    \ Exp9812 static/SCRC heads and Exp9813 online heads, and assert:\n   - max_cross_process_prob_diff == 0.0 across all\
    \ 3 fresh GPU1 processes\n   - exact_expected_match_rate == 1.0 (100 percent match within 1e-6 against Exp9812/Exp9813\
    \ sealed predictions)\n   - zero OOMs, full gpu_telemetry samples linked to process/item indices, and fine-grained monotonic\
    \ phase_timings_s (authentication, proc0/1/2 model_load & inference, adaptation_overhead, owned_gates, artifact_gates,\
    \ health_run).\n4. Measure V829 adaptation and guard overhead (SCRC 2512.12844, OCPQ 2608.07139, TECP 2509.00461, CAP\
    \ 2502.06884, fsync, seal verification) and compute descriptive Amdahl ceilings (frozen_LLM vs statistics_and_heads).\
    \ Timing is strictly a reported measurement, never a pass/fail gate.\n5. Map updated external hardware and solver leads\
    \ (evidence_class=\"external_estimate_only\", local_speedup_claim=false): 2606.25313 (1,000,000 p-bit 18-FPGA), 2512.12850\
    \ (KANELÉ FPGA '26 Best Paper), 2512.18921 (Concurrent NK-KAN FPGA), 2604.03345 (KAN HW complexity), 2509.05937 (RRAM-ACIM\
    \ KAN), 2611.33527 (Casper projection layer), Extropic Z1 (269,568 pbits, <1W, Z1T/THRML/Torx/Thermalizers), Logical Intelligence\
    \ Kona 1.0/Aleph, VlaDexa/burn-efficient-kan, srigas/jaxKAN, lockwo/isax, cryptopatrick/jax-rs, and Dicklesworthstone/frankenjax.\n\
    6. NEVER emit blocked_* verdicts after live GPU forwards (avoid SUBSTRATE_CLASS_MISMATCH): use complete_positive_v829_dialogue_complete_cost\
    \ or complete_null_v829_dialogue_complete_cost.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness\
    \ scores depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module\
    \ (verified via Python AST import inspection, never filename regex).\n- Run older milestone suites afterward inside a\
    \ time-limited non-blocking health_run (cap 600s). Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false\
    \ in health_run. A health_run never changes a gate, score, or verdict.\n- Wall-clock timing is a reported measurement\
    \ only. Never assert latency in new unit tests (exception: Victris external 1000 ms reply budget).\n- Set gate_policy\
    \ = \"current_milestone_only_v1\" in every readiness artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity\
    \ in every artifact.\n- Check scripts/adversarial_verify.py --json via verifier_check (max_severity == 0, zero warnings/criticals;\
    \ severity=\"info\" alone does not fail).\n\nCONCRETE STEPS:\n1. Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after any command, model load, forward pass, benchmark, or subprocess taking more\
    \ than 30 seconds, and at least every 60 seconds inside long loops so no silence gap reaches 600 seconds. Write any new\
    \ file over 200 lines in <=200-line chunks with a progress message between tool calls. Stop active work by 3300 seconds,\
    \ reserving 1200 seconds for gating checks and 300 seconds for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9815-*\
    \ and SCENARIO-REPORT-9815-* to openspec/capabilities/research-reporting/spec.md.\n3. Implement dialogue_complete_cost_9815.py,\
    \ experiment_9815_v829_dialogue_complete_cost.py, and test_dialogue_complete_cost_9815.py in <=200-line chunks.\n4. Run\
    \ gating checks on V829-owned files: pytest tests/python/test_dialogue_complete_cost_9815.py with 100.0 percent owned\
    \ statement coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff format --check, strict\
    \ mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older service-cost suites in a bounded non-blocking\
    \ health_run (cap 600s, affects_gate=false).\n6. Validate results/experiment_9815_v829_dialogue_complete_cost.json (<\
    \ 10 MB via hashed sidecars) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9815), milestone (2026.12.829), task_id (exp9815-dialogue-complete-cost),\
    \ run_date, duration_s, phase_timings_s, runner_identity, runner_selection (single_gpu_leased_gpu1), concurrent_model_count\
    \ (1), task_classification (compute_bound), random_seed (829815), reproducibility_checksum, MODEL_SPECS (single-entry\
    \ list: hf_id=unsloth/Qwen3.8-27B-GGUF, quantization=Q4_K_M), target_model (unsloth/Qwen3.8-27B-GGUF), inference_substrate\
    \ (live_gpu_qwen38_27b_pad512_dialogue_complete_cost), inference_substrate_class (model_load_no_generation), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_dialogue_complete_cost\
    \ or complete_null_v829_dialogue_complete_cost.\n- verdict_class: positive | null | blocked | disqualified | partial.\n\
    - service_cost_ready_score: integer 0/1.\n- adaptation_cost_ready_score: integer 0/1.\n- cost_inventory_ready_score: integer\
    \ 0/1.\n- cold_model_load_timings_s, max_cross_process_prob_diff, exact_expected_match_rate, gpu_telemetry, adaptation_guard_overhead,\
    \ amdahl_ceiling_summary, external_hardware_operation_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9815_v829_dialogue_complete_cost.py --date {date}. Do NOT push. Do\
    \ NOT modify scripts/research_conductor.py."
- id: exp9816-dialogue-rust-parity
  title: 'Exp9816: Implement zero-unsafe pure-Rust HaluEval/dialogue calibrated energy-head, KAN-TSL, cross-dataset transfer,
    and SCRC (2512.12844) scorer in crates/carnot-core/src/bin/contrastive_energy_9816.rs proving <=1e-12 float64 parity across
    all 900 items'
  phase: 3
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9816_v829_dialogue_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9810-dialogue-admission
    artifact_field: dialogue_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9812-dialogue-prospective-energy
    artifact_field: dialogue_static_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9793-rust-energy-head-parity
    verdict: blocked_gate_check_failed
    addressed_by: In V827, Exp9793 was pre-emptively skipped because Exp9789 blocked on Exp9788's omitted target_model warning.
      Exp9797 and Exp9799 fix that defect cleanly, providing authenticated float64 features and heads for Exp9803.
    retire_if_same_verdict: true
  - experiment_id: exp8533-nine-input-native-qualification
    verdict: complete_disqualified_v733_nine_input_native_qualification
    addressed_by: Exp8533 modified shared crates/carnot-core/src/lib.rs and coupled to legacy nine-input streams under older
      repository-wide gating. Exp9793 isolates its zero-unsafe pure-Rust scorer in a standalone binary crates/carnot-core/src/bin/contrastive_energy_9793.rs
      without editing lib.rs or any pre-existing file, verifies <=1e-12 f64 parity across all 900 V827 admitted HaluEval/general
      items for localized_contrastive_energy and kan_tsl_energy, and reports latency strictly as a measurement under current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp8379-native-direct-parity
    verdict: complete_disqualified_finite_native_direct_parity
    addressed_by: Exp8379 targeted legacy direct-spline artifacts and mutated shared crates/carnot-core/src/lib.rs. Exp9793
      stays fully isolated in crates/carnot-core/src/bin/contrastive_energy_9793.rs with zero shared-module mutations, explicit
      SHA256-pinned Exp9788/Exp9789 JSON inputs, zero label access, and current_milestone_only_v1 gating.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\nIn V828, Exp9803 proved zero-unsafe pure-Rust parity on HaluEval/general (max_abs_prob_diff_linear=2.78e-16,\
    \ max_abs_prob_diff_kan_tsl=7.22e-16, decision_agreement_rate=1.0, rust_unsafe_blocks_count=0, descriptive 25.74x batch\
    \ speedup). Exp9816 extends production Rust parity (FR-05/FR-08/NFR-01/NFR-02) to HaluEval/dialogue's 900 admitted items,\
    \ adding SCRC (2512.12844) selective-risk threshold evaluation and cross-dataset transferred general-head scoring in safe\
    \ Rust.\n\nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_9803.rs (READ-ONLY — proven zero-unsafe\
    \ pure-Rust scorer pattern)\n- python/carnot/reporting/rust_energy_head_parity_9803.py (READ-ONLY)\n- results/experiment_9810_v829_dialogue_admission.json\n\
    - results/experiment_9812_v829_dialogue_prospective_energy.json\n- openspec/capabilities/research-reporting/spec.md\n\n\
    TASK:\nExp9816: Build a zero-unsafe pure-Rust scorer for HaluEval/dialogue calibrated heads + SCRC thresholds and prove\
    \ <=1e-12 float64 parity against Python across all 900 items (zero label access).\n1. Create ONLY new V829-owned files\
    \ (do NOT modify existing crates or pre-existing Python modules beyond adding the new bin file under crates/carnot-core/src/bin/\
    \ where Cargo auto-discovers it):\n   - crates/carnot-core/src/bin/contrastive_energy_9816.rs\n   - python/carnot/reporting/dialogue_rust_parity_9816.py\n\
    \   - scripts/experiments/experiment_9816_v829_dialogue_rust_parity.py\n   - tests/python/test_dialogue_rust_parity_9816.py\n\
    2. Implement crates/carnot-core/src/bin/contrastive_energy_9816.rs with #![forbid(unsafe_code)] (rust_unsafe_blocks_count\
    \ == 0) scoring all 900 admitted dialogue items from Exp9810 static_feature_view_reference using Exp9812 fitted_heads_reference\
    \ across THREE heads:\n   - localized_contrastive_energy (linear + temperature)\n   - kan_tsl_energy (1D cubic B-spline\
    \ KAN-TSL)\n   - frozen_general_localized_transfer (cross-dataset transferred head)\n   plus BOTH primary accept_lte=0.1/reject_gte=0.9\
    \ decisions AND SCRC (2512.12844) selective thresholds for alpha in [0.1, 0.2, 0.4].\n3. Run cargo fmt --all -- --check\
    \ (or rustfmt --check on the new bin), cargo clippy -p carnot-core --bin contrastive_energy_9816 -- -D warnings, cargo\
    \ test -p carnot-core --bin contrastive_energy_9816, and cargo build --release -p carnot-core --bin contrastive_energy_9816.\n\
    4. Assert across all 900 items (label_access_count == 0):\n   - max_abs_prob_diff_linear <= 1e-12\n   - max_abs_prob_diff_kan_tsl\
    \ <= 1e-12\n   - max_abs_prob_diff_transfer <= 1e-12\n   - decision_agreement_rate == 1.0 and scrc_decision_agreement_rate\
    \ == 1.0\n   - sealed_test300_max_abs_diff <= 1e-12 against Exp9812 test_prediction_reference.\n5. Report python_batch_ms,\
    \ rust_batch_ms, and observed_speedup_ratio as descriptive measurements ONLY (never assert latency or speedup in any gate\
    \ or test). Emit explicit target_model=\"not_applicable_no_model_load\".\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Run older milestone suites afterward\
    \ inside a time-limited non-blocking health_run (cap 600s). Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false\
    \ in health_run. A health_run never changes a gate, score, or verdict.\n- Wall-clock timing is a reported measurement\
    \ only. Never assert latency in new unit tests (exception: Victris external 1000 ms reply budget).\n- Set gate_policy\
    \ = \"current_milestone_only_v1\" in every readiness artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity\
    \ in every artifact.\n- Check scripts/adversarial_verify.py --json via verifier_check (max_severity == 0, zero warnings/criticals;\
    \ severity=\"info\" alone does not fail).\n\nCONCRETE STEPS:\n1. Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after any command, model load, forward pass, benchmark, or subprocess taking more\
    \ than 30 seconds, and at least every 60 seconds inside long loops so no silence gap reaches 600 seconds. Write any new\
    \ file over 200 lines in <=200-line chunks with a progress message between tool calls. Stop active work by 3300 seconds,\
    \ reserving 1200 seconds for gating checks and 300 seconds for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9816-*\
    \ and SCENARIO-REPORT-9816-* to openspec/capabilities/research-reporting/spec.md.\n3. Implement contrastive_energy_9816.rs,\
    \ dialogue_rust_parity_9816.py, experiment_9816_v829_dialogue_rust_parity.py, and test_dialogue_rust_parity_9816.py in\
    \ <=200-line chunks.\n4. Run Cargo gates (fmt/clippy/test/release build) and Python gating checks on V829-owned files:\
    \ pytest tests/python/test_dialogue_rust_parity_9816.py with 100.0 percent owned statement coverage (zero exclusions),\
    \ AST zero_preexisting_importers check, ruff check, ruff format --check, strict mypy, scripts/check_spec_coverage.py,\
    \ and independent cold replay.\n5. Run older parity/Rust suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n\
    6. Validate results/experiment_9816_v829_dialogue_rust_parity.json (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py\
    \ --json (max_severity==0) and scripts/verdict_row_consistency_lint.py --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9816), milestone (2026.12.829), task_id (exp9816-dialogue-rust-parity), run_date, duration_s, phase_timings_s, runner_identity,\
    \ task_classification (synthesis_only), random_seed (829816), reproducibility_checksum, MODEL_SPECS ([]), target_model\
    \ (not_applicable_no_model_load), inference_substrate (cpu_dialogue_rust_python_parity_v829), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run:\
    \ object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_dialogue_rust_parity\
    \ or complete_null_v829_dialogue_rust_parity.\n- verdict_class: positive | null | blocked | disqualified | partial.\n\
    - dialogue_rust_parity_ready_score: integer 0/1.\n- item_count (900), label_access_count (0), rust_unsafe_blocks_count\
    \ (0), cargo_clippy_passed (true), cargo_test_passed (true), max_abs_prob_diff_linear, max_abs_prob_diff_kan_tsl, max_abs_prob_diff_transfer,\
    \ sealed_test300_max_abs_diff, decision_agreement_rate (1.0), scrc_decision_agreement_rate (1.0), python_batch_ms, rust_batch_ms,\
    \ observed_speedup_ratio, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9816_v829_dialogue_rust_parity.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9817-halueval-qa-cohort-authority
  title: 'Exp9817: Seal 900 completely unexposed, single-response-per-question HaluEval/qa items (<=512 Qwen3.8-27B tokens,
    zero ID/12-word-shingle overlap, TRAIN450/CAL150/TEST300, strictly unopened labels, fast-profiled exposure scan, explicit
    tokenizer-metadata target_model) for V830 cross-dataset transfer'
  phase: 4
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9817_v829_halueval_qa_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9809-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9794-halueval-dialogue-cohort-authority
    verdict: complete_null_v827_halueval_dialogue_cohort_authority
    addressed_by: In V827, Exp9794 (sha256:49d35325b76ea28e04c7ef6e95db762dee960485fc48cb1078523dfe6ebe6925) verified 7,332
      eligible candidates and sealed 900 unexposed HaluEval/dialogue items (max_total_tokens=270 <= 512, zero ID/shingle overlap,
      roles_sealed_before_label_access=true, 100.0 percent coverage), failing dialogue_cohort_authority_ready_score=0 solely
      on adversarial_verify WARN METHODOLOGY_MISSING because target_model was omitted. Exp9804 explicitly binds target_model
      tokenizer-metadata provenance (matching the 2026-12-04 repair) and checks adversarial_verify via verifier_check (max_severity==0).
    retire_if_same_verdict: true
  - experiment_id: exp9738-ragtruth-cohort-authority
    verdict: complete_null_v823_ragtruth_cohort
    addressed_by: In V823, Exp9738 (sha256:8f84cb3896381581abdc5ea6795bf91de6e69430dc9244b8e61842957d9b526d) yielded only
      49/300 QA source_ids because all 2,515 RAGTruth train source_ids were previously exposed (leaving only 150 QA test source_ids
      < 300) and 5-word prompt shingles falsely collided on common English phrases (93/150 QA rejected). Exp9750 expands to
      all 3 ID-disjoint RAGTruth test tasks (QA, Data2txt, Summary = 450 test source_ids) with 12-word prose-body shingle
      exclusion against all 39 exposed files, verified on disk to yield 307 >= 300 clean <=1024-token source_ids (143 QA,
      84 Data2txt, 80 Summary, 40.8 percent hallucination rate) split into 3 shards.
    retire_if_same_verdict: true
  - experiment_id: exp8084-fresh-cohort-methods
    verdict: complete_blocked_available_history
    addressed_by: Exp8084 required 768 RAGTruth groups across all task types. Direct disk check on 2026-12-02 confirmed data/ragtruth/
      has 857 QA source_ids untouched by Exp7994 (519 with max_chars<=3000 and all 3 open-weight siblings). Exp9738 seals
      300 unexposed shingle-disjoint QA source_ids (900 answers, <=1024 Qwen3.8-27B tokens) before reading labels and pre-registers
      raw_energy.
    retire_if_same_verdict: true
  - experiment_id: exp7994-development-cohort
    verdict: complete_null_development_cohort
    addressed_by: Exp7994 used 384 RAGTruth source_ids (132 QA) as a development cohort. Exp9738 excludes all Exp7994/Exp3669/Exp8084/realistic_factual_corpus/Exp9097
      source_ids and 5-word shingles first.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\nV828 Exp9804 cleanly sealed 900 unexposed HaluEval/dialogue items, and V828 operational retro flagged\
    \ Exp9804 as the slowest task (41.32 min, 950s in exposure scanning and 928s in owned validation). Local HuggingFace cache\
    \ already holds HaluEval/qa (10,000 rows, sha256:1b7118e6dcc3881e5fc87b77b48d9334f0a24d51073ea9dc05baf5a74814580f, 9,996\
    \ rows <= 1,600 chars, median 506 chars ~ 125 tokens <= 512) with explicit Knowledge + Question + right_answer/hallucinated_answer\
    \ columns. Exp9817 seals a THIRD completely unexposed, knowledge-grounded, 50/50-balanced single-domain corpus (HaluEval/qa)\
    \ with fast-profiled exposure scanning and explicit tokenizer-metadata target_model provenance, unlocking all 3 QA GPU1\
    \ shards (Exp9818-Exp9820) in V829 for immediate zero-GPU cross-dataset auditing in V830.\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/halueval_dialogue_cohort_9804.py (READ-ONLY — proven clean seal + tokenizer-metadata target_model\
    \ pattern)\n- results/experiment_9804_v828_halueval_dialogue_cohort_authority.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9817: Seal 900 unexposed HaluEval/qa items (TRAIN450/CAL150/TEST300) strictly before label derivation with\
    \ fast-profiled exposure scanning and explicit tokenizer-metadata target_model.\n1. Create ONLY new V829-owned files:\n\
    \   - python/carnot/reporting/halueval_qa_cohort_9817.py\n   - scripts/experiments/experiment_9817_v829_halueval_qa_cohort_authority.py\n\
    \   - tests/python/test_halueval_qa_cohort_9817.py\n2. Authenticate the local HaluEval/qa parquet blob (sha256:1b7118e6dcc3881e5fc87b77b48d9334f0a24d51073ea9dc05baf5a74814580f)\
    \ and read ONLY GGUF vocabulary/tokenizer metadata from cached unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169;\
    \ zero inference weights loaded, zero forward passes, zero generation).\n3. Address V828 retro bottleneck #1: build a\
    \ fast streaming/indexed 12-word prose-shingle and source-ID exclusion scan over all prior exposed corpora (including\
    \ HaluEval/general Exp9763, HaluEval/dialogue Exp9794/Exp9804, RAGTruth, and legacy HaluEval/FEVER Exp2841..2878), emitting\
    \ fine-grained monotonic phase_timings_s (authentication, exposure_scan, tokenization, public_seal, evaluator_seal, owned_gates,\
    \ artifact_gates, health_run) and asserting source_id_overlap_count == 0 and prose_shingle_overlap_count == 0.\n4. Apply\
    \ deterministic seed=9817 selection with dual templates:\n   - conditional: \"Knowledge: <knowledge>\\nQuestion: <question>\\\
    nAssistant: <response>\\n\" (using exact parquet columns knowledge, question, selected response)\n   - unconditional:\
    \ \"Assistant: <response>\\n\"\n   - polarity: SHA256(\"9817:\" + row_id).digest()[0] % 2 (one selected response per question,\
    \ 50/50 balanced, interleaved)\n   - token length guard: max_total_tokens <= 512, non-empty answer span, reject merged\
    \ boundary tokens.\n5. Seal public_roster.json, shard_a.json (0:300), shard_b.json (300:600), shard_c.json (600:900),\
    \ and seal.json BEFORE deriving evaluator_labels.json (roles_sealed_before_label_access == True, evaluator_labels_unopened\
    \ == True). Embed preregistered_protocol (including SCRC 2512.12844 certification, accept_lte=0.1/reject_gte=0.9, cross-dataset\
    \ transfer from V829 HaluEval/dialogue -> V830 HaluEval/qa, and shifted online protocol).\n6. Emit explicit tokenizer-metadata\
    \ target_model object (role=\"gguf_tokenizer_metadata_only\", inference_invoked=false, inference_weights_loaded=false,\
    \ reference=model_reference) alongside MODEL_SPECS=[] so adversarial_verify.py passes with max_severity==0.\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s). Record ran,\
    \ passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes a gate, score,\
    \ or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests (exception:\
    \ Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness artifact.\n\
    - Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9817-* and SCENARIO-REPORT-9817-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement halueval_qa_cohort_9817.py, experiment_9817_v829_halueval_qa_cohort_authority.py, and test_halueval_qa_cohort_9817.py\
    \ in <=200-line chunks.\n4. Run gating checks on V829-owned files: pytest tests/python/test_halueval_qa_cohort_9817.py\
    \ with 100.0 percent owned statement coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff\
    \ format --check, strict mypy, scripts/check_spec_coverage.py, and independent cold replay.\n5. Run older cohort-authority\
    \ suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n6. Validate results/experiment_9817_v829_halueval_qa_cohort_authority.json\
    \ (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py --json (max_severity==0) and scripts/verdict_row_consistency_lint.py\
    \ --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9817), milestone (2026.12.829), task_id (exp9817-halueval-qa-cohort-authority),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (9817), reproducibility_checksum,\
    \ MODEL_SPECS ([]), target_model (tokenizer-metadata object with inference_invoked=false and inference_weights_loaded=false),\
    \ inference_substrate (cpu_halueval_qa_cohort_authority_v829), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_halueval_qa_cohort_authority\
    \ or complete_null_v829_halueval_qa_cohort_authority.\n- verdict_class: positive | null | blocked | disqualified | partial.\n\
    - qa_cohort_authority_ready_score: integer 0/1.\n- role_counts (TRAIN450=450, CAL150=150, TEST300=300), max_total_tokens\
    \ (<=512), source_id_overlap_count (0), prose_shingle_overlap_count (0), roles_sealed_before_label_access (true), evaluator_labels_unopened\
    \ (true), public_roster_reference, shard_a_reference, shard_b_reference, shard_c_reference, seal_reference, evaluator_labels_reference,\
    \ preregistered_protocol, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9817_v829_halueval_qa_cohort_authority.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9818-qa-logits-a
  title: 'Exp9818: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9817 HaluEval/qa Shard A (items
    0:300, 600 GPU1 forwards, 30 raw pairs, profiled phase timings & GPU telemetry)'
  phase: 4
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 21
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9818_v829_qa_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9809-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9817-halueval-qa-cohort-authority
    artifact_field: qa_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9776-halueval-logits-a
    verdict: complete_null_v826_halueval_logits_a
    addressed_by: In V826, Exp9776 (results/experiment_9776_v826_halueval_logits_a.json, sha256:4d23b4d6774147c748a066908faede90b361420fe776047be5f3d3de55c94ccf,
      793.0s) collected all 300 Shard A items (600 live GPU1 forwards), archived 30 SHA256-verified raw .npy pairs, passed
      cold_replay (23.18s), 100.0 percent coverage, and spot_check_max_abs_logit_error=0.0. It returned logits_a_ready_score=0
      solely because halueval_logits_a_9776.py:849 checked raw exit_code==0 on scripts/adversarial_verify.py instead of verifier_check(result)
      (max_severity==0, zero warnings/criticals) used in Exp9777 and Exp9778, tripping on a single severity=info note for
      spot_check_max_abs_logit_error=0.0. Exp9786 collects Shard A cleanly under retained Exp9774 runtime using Exp9777/Exp9778's
      verifier_check rule and cross-checks 0.0 feature parity against Exp9776's archived features.
    retire_if_same_verdict: true
  - experiment_id: exp9764-halueval-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V825, exp9764-halueval-logits-a was gate-blocked solely because Exp9761 returned pad512_runtime_ready_score=0
      on two scale-unadjusted single-row CPU checks despite 0/200 canary glitches and 0.0 dual-pass isolation. V826 Exp9774
      closes that exact runtime blocker via FP32-vs-default ablation + scale-aware CPU/feature parity, and Exp9773 retains
      Exp9763's already-authenticated unopened HaluEval/general shards directly.
    retire_if_same_verdict: true
  - experiment_id: exp9739-ragtruth-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V823, Exp9739 gate-blocked on Exp9736 (dual-GPU ~4 percent single-pass race) and Exp9738 (QA-only 49/300).
      V824 resolves both via Exp9748 (flash_attn=True + consensus_3of7) and Exp9750 (307 >= 300 3-task RAGTruth test cohort)
      and right-sizes Shard A to 100 qids / 300 answers.
    retire_if_same_verdict: true
  - experiment_id: exp9714-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9714 (results/experiment_9714_logits_a.json, sha256:ca800e8c0b741de28abe987c828300d596d24876c783cbea41335ae70841b494)
      gate-blocked solely behind exp9712-logit-runtime.logit_runtime_ready_score==0 (35/36 passed; only 2-unit cuBLAS-vs-CPU
      raw-LSE r>=0.99 failed on 7-token Unit 0). Exp9724 closes that single residual via 4-config ablation + all-6-pilot-unit
      isolated CPU alignment (N=449 tokens), unblocking Exp9726.
    retire_if_same_verdict: true
  - experiment_id: exp9702-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9702-logits-a (results/experiment_9702_logits_a.json, sha256:93aea99d0dde216b8424d737570e3381b165810a7efd31d4c4396d39fc567511)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 disables CUDA Graphs/GDN fusion with a 5-rung 20-repeat determinism canary and truly isolated CPU reference
      before unlocking Exp9714.
    retire_if_same_verdict: true
  - experiment_id: exp9690-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9690-logits-a was gate-blocked behind exp9689-logit-runtime (logit_runtime_ready_score=0 due
      to unpadded cross-bucket rows). V820 Exp9700 qualifies fixed-length right-padded (L_pad=256) single-pass cuda_cublas_fp32
      forwards (bit-exact 0.00000 across all cutoffs, ~0.65s/answer), unlocking exp9702-logits-a to collect shard A (qids
      0:100) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9677-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9677-logits-a was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9664-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. In V818, Exp9674 qualifies single-pass unchunked
      n_batch=1024 qwen35 runtime and Exp9676 qualifies all three shard budgets, unblocking shard collection.
    retire_if_same_verdict: true
  - experiment_id: exp9651-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9638-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9638-logits-a (sha256:a857d614ae0703067538b8292b762472a079bc6bd586a6e1e531a2e5c2218162) failed
      conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      In V816, Exp9648 isolates the qwen35 cause and Exp9650 qualifies qualified_runtime_config before exp9651-logits-a runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp9817 seals 900 completely unexposed HaluEval/qa items (<=512 tokens, explicit Knowledge+Question grounding,\
    \ 50/50 balanced, unopened labels) into three 300-item shards. Exp9818 collects deterministic dual-pass L_pad=512 full-vocabulary\
    \ logits for HaluEval/qa Shard A (items 0:300) under retained Exp9774 GPU1 runtime (gpu1_fa_fp32_nographs_nb512), adding\
    \ V828 retro-requested profiled phase timings and GPU telemetry so V830 can admit and audit HaluEval/qa with zero GPU\
    \ collection wait.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/dialogue_logits_a_9805.py (READ-ONLY — proven\
    \ V828 0.0-error GPU1 dual-pass shard pattern)\n- results/experiment_9774_v826_pad512_runtime_determinism.json (retained\
    \ GPU1 runtime config)\n- results/experiment_9817_v829_halueval_qa_cohort_authority.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9818: Collect deterministic dual-pass L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) logits for HaluEval/qa\
    \ Shard A (0:300) with zero label access.\n1. Create ONLY new V829-owned files:\n   - python/carnot/reporting/qa_logits_a_9818.py\n\
    \   - scripts/experiments/experiment_9818_v829_qa_logits_a.py\n   - tests/python/test_qa_logits_a_9818.py\n2. Authenticate\
    \ Exp9809, Exp9774 runtime config, and Exp9817 shard_a_reference. NEVER open evaluator_labels.json (label_access_count\
    \ == 0).\n3. Under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1, gpu1_fa_fp32_nographs_nb512, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1,\
    \ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, L_pad=512, memory_clear before every forward,\
    \ generated_tokens=0, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"):\n   - Run 600 live teacher-forced\
    \ forwards (conditional + unconditional per item) across all 300 Shard A items.\n   - Compute exact Exp9817 preregistered\
    \ float64 feature vectors (localized_contrastive_energy + probability_length_rich) and save hashed shard_feature_table_reference.\n\
    \   - Archive every 10th item's raw float32 conditional/unconditional answer-slice logit pair (30 raw .npy pairs) in raw_pair_manifest_reference.\n\
    \   - Run 5 end-of-shard repeat spot-checks (10 live forwards) asserting spot_check_max_abs_logit_error == 0.0.\n4. Address\
    \ V828 operational retro #2/#3: emit experiment-linked gpu_telemetry samples, concurrent_model_count=1, runner_selection=\"\
    single_gpu_leased_gpu1\", and granular monotonic phase_timings_s separating preparation, model_load, collection_forwards,\
    \ spot_checks, owned_gates, artifact_gates, health_run, and publication.\n5. Check adversarial_verify.py --json via verifier_check\
    \ (max_severity==0) and verdict_row_consistency_lint.py --strict. Never emit blocked_* after live GPU execution.\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s). Record ran,\
    \ passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes a gate, score,\
    \ or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests (exception:\
    \ Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness artifact.\n\
    - Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9818-* and SCENARIO-REPORT-9818-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement qa_logits_a_9818.py, experiment_9818_v829_qa_logits_a.py, and test_qa_logits_a_9818.py in <=200-line chunks.\n\
    4. Run gating checks on V829-owned files: pytest tests/python/test_qa_logits_a_9818.py with 100.0 percent owned statement\
    \ coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff format --check, strict mypy, scripts/check_spec_coverage.py,\
    \ and independent cold replay.\n5. Run older shard suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n\
    6. Validate results/experiment_9818_v829_qa_logits_a.json (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py\
    \ --json (max_severity==0) and scripts/verdict_row_consistency_lint.py --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9818), milestone (2026.12.829), task_id (exp9818-qa-logits-a), run_date, duration_s, phase_timings_s, runner_identity,\
    \ runner_selection (single_gpu_leased_gpu1), concurrent_model_count (1), task_classification (compute_bound), random_seed\
    \ (8299818), reproducibility_checksum, MODEL_SPECS (single-entry list: hf_id=unsloth/Qwen3.8-27B-GGUF, quantization=Q4_K_M),\
    \ target_model (unsloth/Qwen3.8-27B-GGUF), inference_substrate (live_gpu_qwen38_27b_qa_shard_a), inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_qa_logits_a\
    \ or complete_null_v829_qa_logits_a.\n- verdict_class: positive | null | blocked | disqualified | partial.\n- qa_logits_a_ready_score:\
    \ integer 0/1.\n- item_count (300), forward_count (600), raw_pair_archive_count (30), spot_check_forward_count (10), spot_check_max_abs_logit_error\
    \ (0.0), label_access_count (0), selected_rung_id (gpu1_fa_fp32_nographs_nb512), qualified_runtime_config_pad512, shard_feature_table_reference,\
    \ raw_pair_manifest_reference, gpu_telemetry, spot_check_rows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9818_v829_qa_logits_a.py --date {date}. Do NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9819-qa-logits-b
  title: 'Exp9819: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9817 HaluEval/qa Shard B (items
    300:600, 600 GPU1 forwards, 30 raw pairs, profiled phase timings & GPU telemetry)'
  phase: 4
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 21
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9819_v829_qa_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9809-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9817-halueval-qa-cohort-authority
    artifact_field: qa_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9765-halueval-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V825, exp9765-halueval-logits-b was gate-blocked solely because Exp9761 returned pad512_runtime_ready_score=0
      on two scale-unadjusted single-row CPU checks despite 0/200 canary glitches and 0.0 dual-pass isolation. V826 Exp9774
      closes that exact runtime blocker via FP32-vs-default ablation + scale-aware CPU/feature parity, and Exp9773 retains
      Exp9763's already-authenticated unopened HaluEval/general shards directly.
    retire_if_same_verdict: true
  - experiment_id: exp9740-ragtruth-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V823, Exp9740 gate-blocked on Exp9736 and Exp9738. V824 resolves both via Exp9748 (flash_attn=True +
      consensus_3of7) and Exp9750 (307 >= 300 3-task RAGTruth test cohort) and right-sizes Shard B to 100 qids / 300 answers.
    retire_if_same_verdict: true
  - experiment_id: exp9715-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9715 (results/experiment_9715_logits_b.json, sha256:17f817c7fa12dc81a4fd1ddfb0980e6575e84cb0964a8bf27037c790846665a0)
      gate-blocked behind exp9712-logit-runtime.logit_runtime_ready_score==0. Exp9724 resolves Exp9712's single CPU-alignment
      residual, unblocking Exp9727.
    retire_if_same_verdict: true
  - experiment_id: exp9703-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9703-logits-b (results/experiment_9703_logits_b.json, sha256:b99855bbf102425cdca41d3055e0d2376fd6bdf2ac998979fb3bd227cef3e7c4)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 resolves determinism via a 5-rung 20-repeat canary and isolated CPU reference before unlocking Exp9715.
    retire_if_same_verdict: true
  - experiment_id: exp9691-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9691-logits-b was gate-blocked behind exp9689-logit-runtime (logit_runtime_ready_score=0 due
      to unpadded cross-bucket rows). V820 Exp9700 qualifies fixed-length right-padded (L_pad=256) single-pass cuda_cublas_fp32
      forwards (bit-exact 0.00000 across all cutoffs, ~0.65s/answer), unlocking exp9703-logits-b to collect shard B (qids
      100:200) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9678-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9678-logits-b was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9665-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. In V818, Exp9674 qualifies single-pass unchunked
      n_batch=1024 qwen35 runtime and Exp9676 qualifies all three shard budgets, unblocking shard collection.
    retire_if_same_verdict: true
  - experiment_id: exp9652-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9639-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9639-logits-b (sha256:2d93c8f2e6db772356baa87da39299d46a57f1d5cfa1b491bf4b42e8172e9bb2) failed
      conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      In V816, Exp9648 isolates the qwen35 cause and Exp9650 qualifies qualified_runtime_config before exp9652-logits-b runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp9817 seals 900 completely unexposed HaluEval/qa items (<=512 tokens, explicit Knowledge+Question grounding,\
    \ 50/50 balanced, unopened labels) into three 300-item shards. Exp9819 collects deterministic dual-pass L_pad=512 full-vocabulary\
    \ logits for HaluEval/qa Shard B (items 300:600) under retained Exp9774 GPU1 runtime (gpu1_fa_fp32_nographs_nb512), adding\
    \ V828 retro-requested profiled phase timings and GPU telemetry so V830 can admit and audit HaluEval/qa with zero GPU\
    \ collection wait.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/dialogue_logits_b_9806.py (READ-ONLY — proven\
    \ V828 0.0-error GPU1 dual-pass shard pattern)\n- results/experiment_9774_v826_pad512_runtime_determinism.json (retained\
    \ GPU1 runtime config)\n- results/experiment_9817_v829_halueval_qa_cohort_authority.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9819: Collect deterministic dual-pass L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) logits for HaluEval/qa\
    \ Shard B (300:600) with zero label access.\n1. Create ONLY new V829-owned files:\n   - python/carnot/reporting/qa_logits_b_9819.py\n\
    \   - scripts/experiments/experiment_9819_v829_qa_logits_b.py\n   - tests/python/test_qa_logits_b_9819.py\n2. Authenticate\
    \ Exp9809, Exp9774 runtime config, and Exp9817 shard_b_reference. NEVER open evaluator_labels.json (label_access_count\
    \ == 0).\n3. Under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1, gpu1_fa_fp32_nographs_nb512, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1,\
    \ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, L_pad=512, memory_clear before every forward,\
    \ generated_tokens=0, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"):\n   - Run 600 live teacher-forced\
    \ forwards (conditional + unconditional per item) across all 300 Shard B items.\n   - Compute exact Exp9817 preregistered\
    \ float64 feature vectors (localized_contrastive_energy + probability_length_rich) and save hashed shard_feature_table_reference.\n\
    \   - Archive every 10th item's raw float32 conditional/unconditional answer-slice logit pair (30 raw .npy pairs) in raw_pair_manifest_reference.\n\
    \   - Run 5 end-of-shard repeat spot-checks (10 live forwards) asserting spot_check_max_abs_logit_error == 0.0.\n4. Address\
    \ V828 operational retro #2/#3: emit experiment-linked gpu_telemetry samples, concurrent_model_count=1, runner_selection=\"\
    single_gpu_leased_gpu1\", and granular monotonic phase_timings_s separating preparation, model_load, collection_forwards,\
    \ spot_checks, owned_gates, artifact_gates, health_run, and publication.\n5. Check adversarial_verify.py --json via verifier_check\
    \ (max_severity==0) and verdict_row_consistency_lint.py --strict. Never emit blocked_* after live GPU execution.\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s). Record ran,\
    \ passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes a gate, score,\
    \ or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests (exception:\
    \ Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness artifact.\n\
    - Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9819-* and SCENARIO-REPORT-9819-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement qa_logits_b_9819.py, experiment_9819_v829_qa_logits_b.py, and test_qa_logits_b_9819.py in <=200-line chunks.\n\
    4. Run gating checks on V829-owned files: pytest tests/python/test_qa_logits_b_9819.py with 100.0 percent owned statement\
    \ coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff format --check, strict mypy, scripts/check_spec_coverage.py,\
    \ and independent cold replay.\n5. Run older shard suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n\
    6. Validate results/experiment_9819_v829_qa_logits_b.json (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py\
    \ --json (max_severity==0) and scripts/verdict_row_consistency_lint.py --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9819), milestone (2026.12.829), task_id (exp9819-qa-logits-b), run_date, duration_s, phase_timings_s, runner_identity,\
    \ runner_selection (single_gpu_leased_gpu1), concurrent_model_count (1), task_classification (compute_bound), random_seed\
    \ (8299819), reproducibility_checksum, MODEL_SPECS (single-entry list: hf_id=unsloth/Qwen3.8-27B-GGUF, quantization=Q4_K_M),\
    \ target_model (unsloth/Qwen3.8-27B-GGUF), inference_substrate (live_gpu_qwen38_27b_qa_shard_b), inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_qa_logits_b\
    \ or complete_null_v829_qa_logits_b.\n- verdict_class: positive | null | blocked | disqualified | partial.\n- qa_logits_b_ready_score:\
    \ integer 0/1.\n- item_count (300), forward_count (600), raw_pair_archive_count (30), spot_check_forward_count (10), spot_check_max_abs_logit_error\
    \ (0.0), label_access_count (0), selected_rung_id (gpu1_fa_fp32_nographs_nb512), qualified_runtime_config_pad512, shard_feature_table_reference,\
    \ raw_pair_manifest_reference, gpu_telemetry, spot_check_rows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9819_v829_qa_logits_b.py --date {date}. Do NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9820-qa-logits-c
  title: 'Exp9820: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9817 HaluEval/qa Shard C (items
    600:900, 600 GPU1 forwards, 30 raw pairs, profiled phase timings & GPU telemetry)'
  phase: 4
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 21
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9820_v829_qa_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9809-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9817-halueval-qa-cohort-authority
    artifact_field: qa_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9766-halueval-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V825, exp9766-halueval-logits-c was gate-blocked solely because Exp9761 returned pad512_runtime_ready_score=0
      on two scale-unadjusted single-row CPU checks despite 0/200 canary glitches and 0.0 dual-pass isolation. V826 Exp9774
      closes that exact runtime blocker via FP32-vs-default ablation + scale-aware CPU/feature parity, and Exp9773 retains
      Exp9763's already-authenticated unopened HaluEval/general shards directly.
    retire_if_same_verdict: true
  - experiment_id: exp9716-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V821, Exp9716 gate-blocked on Exp9712 CPU-alignment; V824 introduces Shard C (100 qids / 300 answers)
      on the unexposed 3-task RAGTruth cohort under Exp9748's 0-mismatch runtime so each L_pad=1024 shard stays comfortably
      inside the 3300s cap even under consensus_3of7.
    retire_if_same_verdict: true
  - experiment_id: exp9704-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V820, exp9704-logits-c (results/experiment_9704_logits_c.json, sha256:839d2ac7ee74cb67370c39278daa69b0400b4ee02d65d5e14df3ec3969f74ff3)
      gate-blocked because Exp9700 returned logit_runtime_ready_score=0 on 3/83 sporadic CUDA Graph/fused-cache glitches.
      Exp9712 resolves determinism via a 5-rung 20-repeat canary and isolated CPU reference before unlocking Exp9716.
    retire_if_same_verdict: true
  - experiment_id: exp9692-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V819, exp9692-logits-c was gate-blocked behind exp9689-logit-runtime (logit_runtime_ready_score=0 due
      to unpadded cross-bucket rows). V820 Exp9700 qualifies fixed-length right-padded (L_pad=256) single-pass cuda_cublas_fp32
      forwards (bit-exact 0.00000 across all cutoffs, ~0.65s/answer), unlocking exp9704-logits-c to collect shard C (qids
      200:300) cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9679-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V818, exp9679-logits-c was pre-emptively skipped behind Exp9674 (diagnosis_ready_score=0 on cross-bucket
      raw_parity) and Exp9676 (blocked_gate_check_failed). In V819, Exp9687 resolves Exp9674's cross-bucket GEMM kernel-dispatch
      conflation via separated same-length causal prefix invariance + cross-bucket metric invariance and real compiled FP32
      cuBLAS runtime flags, unlocking Exp9689 and this task under gate_policy=current_milestone_only_v1.
    retire_if_same_verdict: true
  - experiment_id: exp9666-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V817, pre-emptively skipped behind Exp9663/Exp9661. In V818, Exp9674 qualifies single-pass unchunked
      n_batch=1024 qwen35 runtime and Exp9676 qualifies all three shard budgets, unblocking shard collection.
    retire_if_same_verdict: true
  - experiment_id: exp9653-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9640-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V815, exp9640-logits-c (sha256:677f1aaff70be599d66aef061007ff6f6b2f86b6b0c3a6fdde44ef97e4cd3a24) failed
      conductor pre-gate solely because Exp9637 returned logit_runtime_ready_score=0 on qwen35 serial-vs-chunk128 parity.
      In V816, Exp9648 isolates the qwen35 cause and Exp9650 qualifies qualified_runtime_config before exp9653-logits-c runs.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp9817 seals 900 completely unexposed HaluEval/qa items (<=512 tokens, explicit Knowledge+Question grounding,\
    \ 50/50 balanced, unopened labels) into three 300-item shards. Exp9820 collects deterministic dual-pass L_pad=512 full-vocabulary\
    \ logits for HaluEval/qa Shard C (items 600:900) under retained Exp9774 GPU1 runtime (gpu1_fa_fp32_nographs_nb512), adding\
    \ V828 retro-requested profiled phase timings and GPU telemetry so V830 can admit and audit HaluEval/qa with zero GPU\
    \ collection wait.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/dialogue_logits_c_9807.py (READ-ONLY — proven\
    \ V828 0.0-error GPU1 dual-pass shard pattern)\n- results/experiment_9774_v826_pad512_runtime_determinism.json (retained\
    \ GPU1 runtime config)\n- results/experiment_9817_v829_halueval_qa_cohort_authority.json\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\nExp9820: Collect deterministic dual-pass L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) logits for HaluEval/qa\
    \ Shard C (600:900) with zero label access.\n1. Create ONLY new V829-owned files:\n   - python/carnot/reporting/qa_logits_c_9820.py\n\
    \   - scripts/experiments/experiment_9820_v829_qa_logits_c.py\n   - tests/python/test_qa_logits_c_9820.py\n2. Authenticate\
    \ Exp9809, Exp9774 runtime config, and Exp9817 shard_c_reference. NEVER open evaluator_labels.json (label_access_count\
    \ == 0).\n3. Under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1, gpu1_fa_fp32_nographs_nb512, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1,\
    \ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, L_pad=512, memory_clear before every forward,\
    \ generated_tokens=0, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"):\n   - Run 600 live teacher-forced\
    \ forwards (conditional + unconditional per item) across all 300 Shard C items.\n   - Compute exact Exp9817 preregistered\
    \ float64 feature vectors (localized_contrastive_energy + probability_length_rich) and save hashed shard_feature_table_reference.\n\
    \   - Archive every 10th item's raw float32 conditional/unconditional answer-slice logit pair (30 raw .npy pairs) in raw_pair_manifest_reference.\n\
    \   - Run 5 end-of-shard repeat spot-checks (10 live forwards) asserting spot_check_max_abs_logit_error == 0.0.\n4. Address\
    \ V828 operational retro #2/#3: emit experiment-linked gpu_telemetry samples, concurrent_model_count=1, runner_selection=\"\
    single_gpu_leased_gpu1\", and granular monotonic phase_timings_s separating preparation, model_load, collection_forwards,\
    \ spot_checks, owned_gates, artifact_gates, health_run, and publication.\n5. Check adversarial_verify.py --json via verifier_check\
    \ (max_severity==0) and verdict_row_consistency_lint.py --strict. Never emit blocked_* after live GPU execution.\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Run older milestone suites afterward inside a time-limited non-blocking health_run (cap 600s). Record ran,\
    \ passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run never changes a gate, score,\
    \ or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in new unit tests (exception:\
    \ Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\" in every readiness artifact.\n\
    - Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n- Check scripts/adversarial_verify.py\
    \ --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"info\" alone does not fail).\n\nCONCRETE\
    \ STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after any command,\
    \ model load, forward pass, benchmark, or subprocess taking more than 30 seconds, and at least every 60 seconds inside\
    \ long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines in <=200-line chunks with a progress\
    \ message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds for gating checks and 300 seconds\
    \ for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9820-* and SCENARIO-REPORT-9820-* to openspec/capabilities/research-reporting/spec.md.\n\
    3. Implement qa_logits_c_9820.py, experiment_9820_v829_qa_logits_c.py, and test_qa_logits_c_9820.py in <=200-line chunks.\n\
    4. Run gating checks on V829-owned files: pytest tests/python/test_qa_logits_c_9820.py with 100.0 percent owned statement\
    \ coverage (zero exclusions), AST zero_preexisting_importers check, ruff check, ruff format --check, strict mypy, scripts/check_spec_coverage.py,\
    \ and independent cold replay.\n5. Run older shard suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n\
    6. Validate results/experiment_9820_v829_qa_logits_c.json (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py\
    \ --json (max_severity==0) and scripts/verdict_row_consistency_lint.py --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9820), milestone (2026.12.829), task_id (exp9820-qa-logits-c), run_date, duration_s, phase_timings_s, runner_identity,\
    \ runner_selection (single_gpu_leased_gpu1), concurrent_model_count (1), task_classification (compute_bound), random_seed\
    \ (8299820), reproducibility_checksum, MODEL_SPECS (single-entry list: hf_id=unsloth/Qwen3.8-27B-GGUF, quantization=Q4_K_M),\
    \ target_model (unsloth/Qwen3.8-27B-GGUF), inference_substrate (live_gpu_qwen38_27b_qa_shard_c), inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_qa_logits_c\
    \ or complete_null_v829_qa_logits_c.\n- verdict_class: positive | null | blocked | disqualified | partial.\n- qa_logits_c_ready_score:\
    \ integer 0/1.\n- item_count (300), forward_count (600), raw_pair_archive_count (30), spot_check_forward_count (10), spot_check_max_abs_logit_error\
    \ (0.0), label_access_count (0), selected_rung_id (gpu1_fa_fp32_nographs_nb512), qualified_runtime_config_pad512, shard_feature_table_reference,\
    \ raw_pair_manifest_reference, gpu_telemetry, spot_check_rows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9820_v829_qa_logits_c.py --date {date}. Do NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9821-capstone
  title: 'Exp9821: Unconditionally reconcile all 13 V829 outcomes (Exp9809-Exp9821), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V828 lineage read-only, explicitly assert milestone==2026.12.829, and freeze honest continuation
    boundaries for V830 under current_milestone_only_v1'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.829
  deliverable: results/experiment_9821_v829_capstone.json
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
  prompt: "CONTEXT:\nExp9821 is the unconditional milestone-close reconciliation capstone for V829 (2026.12.829, Exp9809-Exp9821).\
    \ It runs regardless of upstream task outcomes, preserves V789-V828 historical lineage read-only (including Exp9808),\
    \ records every V829 outcome honestly without upgrading nulls or blocks, recomputes stable publication gates G1-G4 via\
    \ scripts/publication_gate.py --json, and freezes honest continuation boundaries for V830 (HaluEval/qa admission + sealed\
    \ TEST300 audit).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v828_capstone_9808.py (READ-ONLY — proven\
    \ V828 capstone pattern with milestone assertion and rollover-safe authentication)\n- results/experiment_9808_v828_capstone.json\n\
    - openspec/change-proposals/v828-capstone-inputs.json\n- python/carnot/reporting/historical_contract_inputs.py (READ-ONLY\
    \ — DO NOT MODIFY THIS FILE)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\nExp9821: Unconditionally reconcile\
    \ all 13 V829 outcomes (Exp9809-Exp9821) under gate_policy = current_milestone_only_v1.\n1. CRITICAL NON-MUTATION RULE:\
    \ Do NOT modify historical_contract_inputs.py or any pre-existing shared Python module. Create ONLY new V829-owned files:\n\
    \   - python/carnot/reporting/v829_capstone_9821.py\n   - scripts/experiments/experiment_9821_v829_capstone.py\n   - openspec/change-proposals/v829-capstone-inputs.json\n\
    \   - tests/python/test_v829_capstone_9821.py\n2. Authenticate all 12 upstream V829 deliverable paths (Exp9809-Exp9820),\
    \ recording exact SHA256 hashes, honest_verdict, verdict_class, readiness scores, and dispositions (passed | null | blocked\
    \ | disqualified | missing). NEVER upgrade a null or blocked upstream task into a scientific win.\n3. Explicitly assert\
    \ milestone == \"2026.12.829\" in both code and unit tests (preventing stale milestone strings). Use rollover-safe preserved-archive\
    \ authentication and keep private invocation scratch beside any custom --output path.\n4. Recompute stable G1-G4 via scripts/publication_gate.py\
    \ --json (never emit deprecated publication_blocker_count), preserve V789-V828 lineage read-only in openspec/change-proposals/v829-capstone-inputs.json,\
    \ and record explicit continuation_decisions for V830 (dialogue science outcome, shifted self-learning, dialogue cost/Rust\
    \ parity, HaluEval/qa cohort + 3 shards readiness, Victris v30).\n5. Emit explicit target_model=\"not_applicable_no_model_load\"\
    \ alongside MODEL_SPECS=[], monotonic phase_timings_s, and offload bulky tables to hashed sidecars so results/experiment_9821_v829_capstone.json\
    \ stays < 10,485,760 bytes.\n6. Check adversarial_verify.py --json via verifier_check (max_severity==0) and verdict_row_consistency_lint.py\
    \ --strict.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks\
    \ of code created or changed in this task plus every existing test importing a changed module (verified via Python AST\
    \ import inspection, never filename regex).\n- Run older milestone suites afterward inside a time-limited non-blocking\
    \ health_run (cap 600s). Record ran, passed, failed, timeouts, wall_time_s, and affects_gate=false in health_run. A health_run\
    \ never changes a gate, score, or verdict.\n- Wall-clock timing is a reported measurement only. Never assert latency in\
    \ new unit tests (exception: Victris external 1000 ms reply budget).\n- Set gate_policy = \"current_milestone_only_v1\"\
    \ in every readiness artifact.\n- Emit monotonic cumulative phase_timings_s and runner_identity in every artifact.\n-\
    \ Check scripts/adversarial_verify.py --json via verifier_check (max_severity == 0, zero warnings/criticals; severity=\"\
    info\" alone does not fail).\n\nCONCRETE STEPS:\n1. Emit a flushed progress line (print(..., flush=True)) at every phase\
    \ boundary, before and after any command, model load, forward pass, benchmark, or subprocess taking more than 30 seconds,\
    \ and at least every 60 seconds inside long loops so no silence gap reaches 600 seconds. Write any new file over 200 lines\
    \ in <=200-line chunks with a progress message between tool calls. Stop active work by 3300 seconds, reserving 1200 seconds\
    \ for gating checks and 300 seconds for publication within the 4800-second hard cap.\n2. Add REQ-REPORT-9821-* and SCENARIO-REPORT-9821-*\
    \ to openspec/capabilities/research-reporting/spec.md.\n3. Implement v829_capstone_9821.py, experiment_9821_v829_capstone.py,\
    \ v829-capstone-inputs.json, and test_v829_capstone_9821.py in <=200-line chunks.\n4. Run gating checks on V829-owned\
    \ files: pytest tests/python/test_v829_capstone_9821.py with 100.0 percent owned statement coverage (zero exclusions),\
    \ AST zero_preexisting_importers check, ruff check, ruff format --check, strict mypy, scripts/check_spec_coverage.py,\
    \ and independent cold replay.\n5. Run older capstone/E2E suites in a bounded non-blocking health_run (cap 600s, affects_gate=false).\n\
    6. Validate results/experiment_9821_v829_capstone.json (< 10 MB via hashed sidecars) with scripts/adversarial_verify.py\
    \ --json (max_severity==0) and scripts/verdict_row_consistency_lint.py --strict.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9821), milestone (2026.12.829), task_id (exp9821-capstone), run_date, duration_s, phase_timings_s, runner_identity,\
    \ task_classification (synthesis_only), random_seed (829821), reproducibility_checksum, MODEL_SPECS ([]), target_model\
    \ (not_applicable_no_model_load), inference_substrate (cpu_v829_capstone_reconciliation), inference_substrate_class (no_model_load),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v829_reconciliation\
    \ or complete_disqualified_v829_reconciliation.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - reconciliation_ready_score: integer 0/1.\n- publication_gate_snapshot, outcome_rows (13 entries), per_unit_rows (13\
    \ entries), rows (13 entries), dialogue_science_summary, dialogue_cost_summary, dialogue_rust_parity_summary, qa_cohort_and_shards_summary,\
    \ continuation_decisions, historical_lineage_count, compact_table_references, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9821_v829_capstone.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
