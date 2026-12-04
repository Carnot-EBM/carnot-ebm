# Carnot Research Roadmap v827: V826 Retained L_pad=512 Runtime & Shards B/C, Clean HaluEval/general Shard A & 900-Item Admission, Sealed TEST300 Localized Contrastive Energy & Cross-Domain Shifted Self-Learning (SHIFT-JEV), Native Flash-Attn Service Cost, Pure-Rust Calibrated Energy-Head Parity, HaluEval/dialogue Cohort Authority, and Victris v28

**Milestone:** 2026.12.827
**Created:** 2026-12-04 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.826, complete (`experiments_completed=7` in `results/operational_retro_2026_12_826.json`, `sha256:9cde4056e772cea6ca9c0487f83ce1934aa967d9b6871865789fdc1025e69737`, `95.3 min` total, zero adversarial warnings or criticals). V826 passed its read-only contract (`Exp9773`), qualified `L_pad=512` `flash_attn=True` dual-pass GPU1 runtime (`Exp9774`: `pad512_runtime_ready_score=1`, `dual_pass_isolation_ready_score=1`, `0/200` canary glitches, `0.0` FP32-vs-default shift), passed Victris `v27_exp9775` (`Exp9775`), collected and passed Shard B (`Exp9777`, `logits_b_ready_score=1`) and Shard C (`Exp9778`, `logits_c_ready_score=1`), and passed capstone reconciliation (`Exp9784`). `Exp9776` collected all 300 Shard A items and 30 raw pairs bit-exact (`0.0` spot-check error, `cold_replay` passed) but set `logits_a_ready_score=0` on a single 1-line gate bug (`halueval_logits_a_9776.py:849` required raw `exit_code==0` on info-only `adversarial_verify.py` output instead of `verifier_check` `max_severity==0` used in `Exp9777`/`Exp9778`). `Exp9763`'s `TEST300` labels remain strictly unopened.
**Execution contract:** Exactly **11 tasks, Exp9785 through Exp9795**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V826 preserved queue](research-roadmap-v826-queue-preserved-20261204.yaml) (`sha256:3f26ab67f94fe5a50730b07cf65c8ff21a764f143d64ee1ae7892dda4f23e5e3`) and [V826 preserved design](research-roadmap-v826-preserved-20261204.md) (`sha256:6aba9d51f31fc7cfbb83b4f7f84eb75bac0b370a3ff96385088d9c92c11c5a7e`) are saved byte for byte alongside `openspec/change-proposals/v826-contract-inputs.json` (`sha256:bd353f5c0f11f27c0361c643ada334efafd9e44b1b608ba7bd44cb1f279d5871`), `openspec/change-proposals/v826-capstone-inputs.json` (`sha256:5c2bc29d02e75ab13ecca7bf3a7521965d457bda1c87afb74a592fc869f90e65`), `results/operational_retro_2026_12_826.json` (`sha256:9cde4056e772cea6ca9c0487f83ce1934aa967d9b6871865789fdc1025e69737`), and all executed V826 artifacts (`Exp9773`–`Exp9779`, `Exp9784`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V826 proved and why V827 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V826 Contract (`Exp9773`) & Capstone (`Exp9784`) | **BOTH PASSED (`contract_ready_score=1`, `v825_cohort_retained_score=1`, `reconciliation_ready_score=1`, zero flags):** kept `historical_contract_inputs.py` read-only and retained `Exp9763` unopened cohort under `current_milestone_only_v1`. | Does not qualify V827's 11-task contract or retain `Exp9774`/`Exp9777`/`Exp9778` directly for V827. |
| `L_pad=512` Dual-Pass Runtime (`Exp9774`) | **PASSED (`pad512_runtime_ready_score=1`, `dual_pass_isolation_ready_score=1`, `1203.0s`):** qualified `gpu1_fa_fp32_nographs_nb512` (`0/200` canary glitches, `0.0` FP32-vs-default shift across all 6 units and 9 `Exp9763` features, isolated CPU `backend_counts=[1]`, pooled `N=892` CPU `r=0.9982..0.9996`, `0.598s/fwd`). | Retained directly by V827 `Exp9785` (`v826_runtime_retained_score=1`), saving 20 minutes of duplicate qualification. |
| Shards B (`Exp9777`) & C (`Exp9778`) | **BOTH PASSED (`logits_b_ready_score=1`, `logits_c_ready_score=1`, `verdict_class=positive`):** collected 600 items (1,200 live GPU1 forwards, 60 SHA256-verified raw `.npy` pairs, `0.0` spot-check error, zero label access, 100.0% coverage). | Retained directly by V827 `Exp9785` (`v826_shards_bc_retained_score=1`), saving 38 minutes of duplicate GPU collection. |
| Shard A (`Exp9776`) | **BIT-EXACT DATA, 1-LINE GATE BUG (`logits_a_ready_score=0`, `793.0s`):** collected all 300 items and 30 SHA256-verified raw `.npy` pairs (`0.0` spot-check error, `cold_replay` passed) but checked raw `exit_code==0` instead of `verifier_check` (`max_severity==0`) on info-only `adversarial_verify.py` output. | Blocked `Exp9779`–`Exp9783`; V827 `Exp9786` collects Shard A cleanly with `verifier_check` and cross-checks `0.0` feature parity against `Exp9776`. |
| Victris `v27_exp9775` (`Exp9775`) | **PASSED (`victris_v27_ready_score=1`, `verdict_class=null` offline, `max_tick_ms=0.975 <= 1000ms`, 27 generations):** qualified `2611.28579`, `2610.28937`, and `2610.27740`. | Offline only (`arena-sim` absent); does not yet include `SHIFT-JEV` (`2610.34329`), `Pause-and-Reflect` (`2605.14098`), or `D2D-CP` (`2611.06320`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`): executing the sealed unexposed `HaluEval/general` `TEST300` audit of `localized_contrastive_energy` vs fair matched controls.** `Exp9763` (unopened cohort), `Exp9774` (`L_pad=512` runtime), and `Exp9777`/`Exp9778` (Shards B/C) are already authenticated on disk. V827 retains all four in `Exp9785`, resolves `Exp9776`'s 1-line `verifier_check` defect cleanly in `Exp9786`, admits all 900 items + 90-pair cold recompute (`diff<=1e-12`) in `Exp9788`, fits and seals 8 prospective calibrated arms (`Exp9789`), and opens `TEST300` once (`Exp9791`, `N=300`, 10,000 paired bootstrap draws, `seed=9763`), while `Exp9794` seals a fresh unexposed `HaluEval/dialogue` cohort (`<=512` tokens) for V828 cross-dataset generalization.
2. **FR-06 / FR-11: autonomous continuous self-learning under distribution shift with certified abstention and gain-gated updates.** `Exp9790` runs cross-domain shifted continuous learning (`V824 RAGTruth prior -> HaluEval/general STREAM450`, 15 delayed blocks) with real E2E-020 exit-73 crash recovery plus non-interfering `SHIFT-JEV` (`2610.34329`), `Pause-and-Reflect` (`2605.14098`), `D2D-CP` (`2611.06320`), and V826/V825 shadows. In parallel, `Exp9787` advances Victris to `v28_exp9787` with `SHIFT-JEV` certified abstention & gain-gated adaptation, `Pause-and-Reflect` conformal score aggregation, `D2D-CP` distribution-to-distribution calibration, and 28-generation Conformal Elo under the external 1000 ms reply gate only.
3. **FR-05 / FR-08 / NFR-01: closing native `flash_attn=True` `service_cost_ready_score=1` and proving zero-unsafe Rust-vs-Python calibrated energy-head parity.** `Exp9792` runs 3 fresh GPU1 processes across the first 100 sealed `TEST300` items against V827's own native `flash_attn=True` heads (`0.0` cross-process drift, `100%` match within `1e-6`, zero `SUBSTRATE_CLASS_MISMATCH`), measures durable adaptation + V827 guard overhead, computes Amdahl ceilings, and maps external hardware leads. `Exp9793` implements a zero-unsafe pure-Rust scorer binary (`crates/carnot-core/src/bin/contrastive_energy_9793.rs`) for `localized_contrastive_energy` and `kan_tsl_energy`, proves `<=1e-12` float64 parity against Python across all 900 admitted items, and reports Python-vs-Rust scoring latency as a measurement only.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V827. Generator weights stay frozen.

## Research recorded before experiment design

The V827 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-04 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *SHIFT-JEV: Certified Abstention and Gain-Gated Continual Adaptation for LLM-Based Decision Models under Distribution Shift* ([`arXiv:2610.34329`](https://arxiv.org/abs/2610.34329), Oct 2026) | Active certified abstention & expected-gain adapter in `Exp9787` (`v28_exp9787`), non-interfering shadow in `Exp9790`–`Exp9791`, guard overhead slice in `Exp9792` | External 1000 ms reply gate only in `Exp9787`; shadow only in `Exp9790`–`Exp9792` |
| *Pause and Reflect: Conformal Aggregation for Chain-of-Thought Reasoning* ([`arXiv:2605.14098`](https://arxiv.org/abs/2605.14098), NeurIPS 2026) | Active weighted conformal aggregator in `Exp9787`, CAL150 score-separability diagnostic in `Exp9789`, non-interfering shadow in `Exp9790`–`Exp9791`, overhead slice in `Exp9792` | Never alters primary static or online bounds |
| *Conformal Prediction for Distribution-to-Distribution Regression* ([`arXiv:2611.06320`](https://arxiv.org/abs/2611.06320), Nov 2026) | Active D2D-CP calibrator in `Exp9787`, non-interfering block-distribution shadow in `Exp9790`–`Exp9791`, overhead slice in `Exp9792` | Descriptive shadow in `Exp9790`–`Exp9791` |
| *When Can Conformal Risk Control Certify LLM Outputs?* ([`arXiv:2606.29054`](https://arxiv.org/abs/2606.29054), Jun 2026) | Descriptive CRC feasibility phase diagram (Hoeffding, empirical Bernstein, betting e-CRC) in `Exp9791` and cross-dataset `HaluEval/general -> HaluEval/dialogue` framing in `Exp9794` | Descriptive diagnostic only; never alters sealed `Exp9763` gates |
| *KAN-TSL* (`2503.01195`), *SVGP-KAN* (`2512.05306`), *KAN vs MLP* (`2611.02856`), `AndresCdo/kan-rust`, `VlaDexa/burn-efficient-kan` | Secondary KAN calibration arms in `Exp9789` and pure-Rust `localized_contrastive_energy` + `kan_tsl_energy` parity scorer in `Exp9793` | Zero `unsafe` Rust; timing reported only |
| *KANELÉ* (`2512.12850`), *KAN HW Complexity* (`2604.03345`), *CPC FPGA* (`2610.31339`), *Parallel Inertia PIM* (`2604.17109`), *Boltzmann Attention* (`2606.12478`), `tchaumeny/RustIsing`, `peapods`, `srigas/jaxKAN`, `lockwo/isax`, `avitai/artifex`, `Dicklesworthstone/frankenjax`, Extropic `Z1`/`TSU`/`THRML`, Logical Intelligence `Kona` | External hardware and solver operation-mapping leads in `Exp9792` | External leads only; zero local FPGA, analogue, or TSU speedup claims |
| *Certified Correctness* (`2608.14569`), *HardNet++* (`2604.19669`), *CFC* (`2603.27403`), *SC-LEC* (`2611.21384`), *Matchability-Aware CP* (`2611.10738`), *Two-Sided Conformal Evidence Sets* (`2611.10335`), *SCoRE* (`2603.24704`), *Thermodynamic Signatures* (`2606.19404`), *Semantic Energy* (`2508.14496`) | Deferred post-cohort reference leads in `Exp9791` | Reference leads only; zero changes to sealed `Exp9763` protocol |

## Architecture

```mermaid
flowchart TD
  O["Retained V825/V826 assets: Exp9763 unopened cohort, Exp9774 L_pad=512 GPU1 runtime, Exp9777 Shard B, Exp9778 Shard C"]
  P["Validation Gate Policy (current_milestone_only_v1) + Non-Mutation Rule: historical_contract_inputs.py read-only; AST importer gate; non-blocking health_run"]
  C["Exp9785: V827 11-task contract, V780-V826 isolation, retain Exp9763 + Exp9774 + Exp9777/Exp9778"]
  A["Exp9786: Clean HaluEval/general Shard A (0:300, 600 GPU1 forwards, verifier_check, cross-run parity vs Exp9776)"]
  V["Exp9787: Victris v28 SHIFT-JEV (2610.34329), Pause-and-Reflect (2605.14098), D2D-CP (2611.06320), 28-Gen Elo"]
  M["Exp9788: Unified 900-item admission (Exp9786 A + Exp9777 B + Exp9778 C) + 90-pair cold recompute (diff<=1e-12)"]
  S["Exp9789: Prospective static localized_contrastive_energy + fair probability_length_rich + 6 controls/KAN arms (TRAIN450/CAL150)"]
  L["Exp9790: Cross-domain shifted self-learning (RAGTruth prior -> STREAM450) + E2E-020 exit-73 recovery + SHIFT-JEV/Pause/D2D shadows"]
  E["Exp9791: One-shot sealed TEST300 audit (N=300, 10k bootstrap, seed=9763, GAP-ORACLE-DISTINCT) + 2606.29054 CRC phase diagram"]
  K["Exp9792: Native flash_attn=True L_pad=512 complete-service cost (3 GPU1 procs, 0.0 drift, 100% native parity) + guard overhead & HW map"]
  R["Exp9793: Pure-Rust calibrated energy-head & KAN-TSL scorer (<=1e-12 parity on 900 items, zero unsafe, FR-05/FR-08/NFR-01)"]
  D["Exp9794: Unexposed HaluEval/dialogue cohort authority (900 items, <=512 tokens, zero overlap, sealed for V828)"]
  Z["Exp9795: Unconditional 11-outcome V827 capstone reconciliation preserving V789-V826 lineage"]
  P --> C
  O --> C
  C --> A --> M
  C --> M
  M --> S --> E
  M --> L --> E
  C -. "static & online method authorities" .-> S
  C -. "online method authority" .-> L
  C --> K
  S --> K
  L --> K
  M --> R
  S --> R
  C --> D
  E --> Z
  K --> Z
  R --> Z
  D --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp9763` sealed `TRAIN450/CAL150/TEST300` roles before label access, and `TEST300` labels remain unopened until `Exp9791` authenticates `Exp9789`'s `prediction_seal_reference` and `Exp9790`'s `online_prediction_seal_reference`. Both GPU tasks (`Exp9786`, `Exp9792`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V827 Contract (Retaining V826 Runtime & Shards B/C), Clean Shard A, and Victris v28 (Exp9785–Exp9787)

`Exp9785` qualifies the 11-task V827 (`2026.12.827`) contract, isolates V780–V826 data-driven in `v827-contract-inputs.json` without modifying `historical_contract_inputs.py`, and directly retains `Exp9763` (`v825_cohort_retained_score=1`), `Exp9774` (`v826_runtime_retained_score=1`), and `Exp9777`/`Exp9778` (`v826_shards_bc_retained_score=1`), saving ~58 minutes of redundant GPU work.

`Exp9786` closes `Exp9776`'s 1-line `adversarial_verify` gate defect by collecting Shard A (`0:300`, 600 live GPU1 forwards, 30 raw `.npy` pairs, 5 spot-check repeats) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime using `Exp9777`/`Exp9778`'s `verifier_check` (`max_severity==0`) rule and verifying `<=1e-12` cross-run feature parity against `Exp9776`.

`Exp9787` advances FR-11 continuous self-learning in Victris from `v27_exp9775` to `v28_exp9787` without modifying older Victris modules, integrating `SHIFT-JEV` (`2610.34329`), `Pause-and-Reflect` (`2605.14098`), `D2D-CP` (`2611.06320`), and 28-generation Conformal Elo under the external 1000 ms reply budget gate only.

## Phase 2 — Unified 900-Item Admission, Prospective Localized Contrastive Energy, and Cross-Domain Shifted Self-Learning (Exp9788–Exp9790)

`Exp9788` admits all 900 unexposed `HaluEval/general` dual-pass items (`Exp9786` Shard A + retained `Exp9777` Shard B + retained `Exp9778` Shard C), cold-recomputes all 90 archived raw `.npy` logit pairs in float64 (`max_abs_recompute_diff <= 1e-12`), and publishes unified static and online feature views with zero label access.

`Exp9789` fulfills the `Energy-Based Calibrated-Decision Training Floor` by fitting and sealing 8 calibrated arms strictly on `TRAIN450/CAL150` (`localized_contrastive_energy` primary, fair `probability_length_rich`, `energy_donor`, `legacy_raw_energy`, `combined_rich`, `prevalence`, `kan_tsl_energy` `2503.01195`, `svgp_kan_energy` `2512.05306`), exporting exact float64 head JSONs, and logging `2611.02856` KAN-vs-linear complexity and `2605.14098` score separability.

`Exp9790` tests FR-11 continuous self-learning under genuine cross-domain shift (`V824 RAGTruth prior -> HaluEval/general STREAM450`, 15 delayed blocks of 30) with local helper isolation, real fresh-subprocess E2E-020 exit-73 crash recovery (`0.0` resume parity), and non-interfering V827 (`SHIFT-JEV`, `Pause-and-Reflect`, `D2D-CP`) + V826 + V825 conformal shadows.

## Phase 3 — One-Shot Sealed TEST300 Audit, Native Flash-Attn Complete Service Cost, and Pure-Rust Parity (Exp9791–Exp9793)

`Exp9791` authenticates `Exp9789` and `Exp9790` prediction seals before opening `Exp9763`'s `TEST300` labels once (`N=300`, 10,000 paired bootstrap draws, `seed=9763`, `tail=0.025`), testing `GAP-ORACLE-DISTINCT` (`independent_generalization_score`, `prospective_energy_increment_score`) and cross-domain continuous self-learning (`shifted_learning_signal_score`), plus length-tertile slices, all 300 per-unit rows, `2606.29054` CRC feasibility phase diagram, shadows, and deferred leads.

`Exp9792` closes `service_cost_ready_score=1` cleanly on retained `Exp9774`'s native `flash_attn=True` `L_pad=512` runtime across 3 fresh GPU1 processes on the first 100 sealed `TEST300` items (600 live forwards) against V827's own native heads (`0.0` drift, `100%` match within `1e-6`, zero `SUBSTRATE_CLASS_MISMATCH`), measuring adaptation + V827 guard overhead, computing Amdahl ceilings, and mapping V827 external hardware/solver leads.

`Exp9793` bridges the verified calibrated scorer to production Rust (FR-05/FR-08/NFR-01/NFR-02) via a zero-unsafe binary at `crates/carnot-core/src/bin/contrastive_energy_9793.rs` that scores all 900 admitted items with `localized_contrastive_energy` and `kan_tsl_energy`, proves `<=1e-12` float64 parity and `100%` decision agreement against Python (zero label access), and reports Python-vs-Rust latency as a measurement only.

## Phase 4 — Unexposed HaluEval/dialogue Cohort Authority and Unconditional V827 Capstone (Exp9794–Exp9795)

`Exp9794` prepares and seals a brand-new 900-item unexposed knowledge-grounded dialogue cohort from cached `HaluEval/dialogue` (`sha256:dcade191fe15536a0e833d642f3566fe1352b0cf8df3b984d62ad5f312725ced`, one response per dialogue row, `<=512` Qwen3.8-27B tokens so it reuses `Exp9774`'s qualified `L_pad=512` runtime directly in V828, zero ID/12-word-shingle overlap, `TRAIN450/CAL150/TEST300` roles sealed before label access).

`Exp9795` unconditionally reconciles all 11 V827 outcomes (`Exp9785`–`Exp9795`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V826 lineage read-only with rollover-safe authentication, emits monotonic `phase_timings_s`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V828.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then time-limited non-blocking `health_run`; 90-pair cold recompute, 8-arm fitting, 10,000-draw bootstrap, real E2E-020 exit-73 recovery, Rust `cargo build --release`/`test`/`clippy`, and `HaluEval/dialogue` cohort sealing. |
| Private disk | At least 6 GiB free for 30 fresh Shard A raw dual-pass logit pairs, hashed sidecars, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Only 2 tasks (`Exp9786` Shard A and `Exp9792` native complete-service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`). |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across both GPU tasks (`Exp9786`, `Exp9792`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9787` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2610.31339` CPC FPGA, `2512.12850` KANELÉ, `2604.03345`, `2604.17109`, `2606.12478`, Extropic `Z1`/`TSU`/`THRML`, Logical Intelligence `Kona`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, emits monotonic `phase_timings_s` and `runner_identity` (plus `gpu_telemetry` and `concurrent_model_count=1` on GPU tasks), and records required field `health_run`.

`Exp9785` uses Claude Opus (`max_turns=100`) for read-only contract isolation and four-asset V825/V826 retention. Formulaic Shard A collection, 900-item admission, pure-Rust scorer parity, and `HaluEval/dialogue` cohort sealing (`Exp9786`, `Exp9788`, `Exp9793`, `Exp9794`) use Codex `gpt-6.1-sol`. Victris v28, prospective static energy, cross-domain shifted self-learning, sealed `TEST300` audit, native complete-service cost, and capstone reconciliation (`Exp9787`, `Exp9789`–`Exp9792`, `Exp9795`, each `max_turns=50`) use Claude Sonnet. Both GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9785`, `Exp9787`, and `Exp9795` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9785-contract | None; authenticate own inputs |
| exp9786-halueval-logits-a | exp9785-contract.contract_ready_score; exp9785-contract.v825_cohort_retained_score; exp9785-contract.v826_runtime_retained_score |
| exp9787-victris-shiftjev-pause-d2d | None; authenticate own inputs |
| exp9788-halueval-admission | exp9786-halueval-logits-a.logits_a_ready_score; exp9785-contract.v826_shards_bc_retained_score; exp9785-contract.v825_cohort_retained_score |
| exp9789-prospective-contrastive-energy | exp9788-halueval-admission.admission_ready_score; exp9785-contract.static_methods_ready_score |
| exp9790-shifted-stream-self-learning | exp9788-halueval-admission.admission_ready_score; exp9785-contract.online_methods_ready_score |
| exp9791-prospective-decision-audit | exp9788-halueval-admission.admission_ready_score; exp9789-prospective-contrastive-energy.static_predictions_ready_score; exp9790-shifted-stream-self-learning.online_predictions_ready_score |
| exp9792-complete-cost | exp9785-contract.v826_runtime_retained_score; exp9789-prospective-contrastive-energy.static_predictions_ready_score; exp9790-shifted-stream-self-learning.online_predictions_ready_score |
| exp9793-rust-energy-head-parity | exp9788-halueval-admission.admission_ready_score; exp9789-prospective-contrastive-energy.static_predictions_ready_score |
| exp9794-halueval-dialogue-cohort-authority | exp9785-contract.contract_ready_score |
| exp9795-capstone | None; authenticate own inputs |

## Task contract

Exactly 11 tasks, Exp9785 through Exp9795, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9785-contract | results/experiment_9785_v827_contract.json |
| 2 | 1 | exp9786-halueval-logits-a | results/experiment_9786_v827_halueval_logits_a.json |
| 3 | 1 | exp9787-victris-shiftjev-pause-d2d | results/experiment_9787_v827_victris_shiftjev_pause_d2d.json |
| 4 | 2 | exp9788-halueval-admission | results/experiment_9788_v827_halueval_admission.json |
| 5 | 2 | exp9789-prospective-contrastive-energy | results/experiment_9789_v827_prospective_contrastive_energy.json |
| 6 | 2 | exp9790-shifted-stream-self-learning | results/experiment_9790_v827_shifted_stream_self_learning.json |
| 7 | 3 | exp9791-prospective-decision-audit | results/experiment_9791_v827_prospective_decision_audit.json |
| 8 | 3 | exp9792-complete-cost | results/experiment_9792_v827_complete_cost.json |
| 9 | 3 | exp9793-rust-energy-head-parity | results/experiment_9793_v827_rust_energy_head_parity.json |
| 10 | 4 | exp9794-halueval-dialogue-cohort-authority | results/experiment_9794_v827_halueval_dialogue_cohort_authority.json |
| 11 | 4 | exp9795-capstone | results/experiment_9795_v827_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.827
milestone_title: V826 Retained L_pad=512 Runtime & Shards B/C, Clean HaluEval/general Shard A & 900-Item Admission, Sealed
  TEST300 Localized Contrastive Energy & Cross-Domain Shifted Self-Learning (SHIFT-JEV), Native Flash-Attn Service Cost, Pure-Rust
  Calibrated Energy-Head Parity, HaluEval/dialogue Cohort Authority, and Victris v28
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9785-contract
  title: 'Exp9785: Qualify 11-task V827 contract with read-only historical_contract_inputs.py (V780-V826 isolation), retain
    Exp9763 cohort, Exp9774 runtime, and Exp9777/Exp9778 Shards B/C under current_milestone_only_v1'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9785_v827_contract.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nV826 (2026.12.826) completed 7 tasks in 95.3 min with zero adversarial\
    \ warnings or criticals (results/operational_retro_2026_12_826.json, sha256:9cde4056e772cea6ca9c0487f83ce1934aa967d9b6871865789fdc1025e69737):\n\
    - Exp9773 (sha256:f6aa7bb3a53e8ff34ba996a07fd26c70ef53e94256a9d2024e4c50dd453a68ef, 683.4s): PASSED (contract_ready_score=1,\
    \ v825_cohort_retained_score=1, read-only historical_contract_inputs.py).\n- Exp9774 (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7,\
    \ 1203.0s): PASSED (pad512_runtime_ready_score=1, dual_pass_isolation_ready_score=1, verdict_class=positive). Qualified\
    \ gpu1_fa_fp32_nographs_nb512 (CUDA_VISIBLE_DEVICES=1, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1,\
    \ CUBLAS_WORKSPACE_CONFIG=:4096:8, pad_length=512, 0/200 canary glitches, 0.0 FP32-vs-default shift, pooled N=892 CPU\
    \ r=0.9982..0.9996, 0.598s/fwd).\n- Exp9775 (sha256:f237801645bd72c721f0f514831ce5c150c2be3cf3aa947a4ef189c3776882e3,\
    \ 149.8s): PASSED (victris_v27_ready_score=1, verdict_class=null offline, max_tick_ms=0.975 <= 1000ms, 27 generations).\n\
    - Exp9777 Shard B 300:600 (sha256:df74f867ba2b779cd129f493bbb40457566ad7c0b0d218ff7603c0a8f627fc33, 1020.3s): PASSED (logits_b_ready_score=1,\
    \ 300 items, 600 GPU1 forwards, 30 raw pairs, spot_check_max_abs_logit_error=0.0, label_access_count=0).\n- Exp9778 Shard\
    \ C 600:900 (sha256:93536446ae3f678a0d58eff48bb9241607c08e3abe7183161b1fd940c8e76fc4, 1250.0s): PASSED (logits_c_ready_score=1,\
    \ 300 items, 600 GPU1 forwards, 30 raw pairs, spot_check_max_abs_logit_error=0.0, label_access_count=0).\n- Exp9776 Shard\
    \ A 0:300 (sha256:4d23b4d6774147c748a066908faede90b361420fe776047be5f3d3de55c94ccf, 793.0s): Collected all 300 items and\
    \ 30 raw pairs bit-exact (spot_check_max_abs_logit_error=0.0, cold_replay passed, 100.0 percent coverage), but set logits_a_ready_score=0\
    \ because halueval_logits_a_9776.py:849 required exit_code==0 on adversarial_verify.py instead of verifier_check (max_severity==0,\
    \ zero warnings/criticals, matching Exp9777/Exp9778).\n- Exp9779 blocked on Exp9776.logits_a_ready_score==1, cascade-blocking\
    \ Exp9780-Exp9783. Therefore Exp9763 evaluator_labels.json remains strictly unopened.\n- Exp9784 (sha256:051c60efa28f16f940b79b125daeda180784a5a2910b1ea8066ee89189aa24d7,\
    \ 617.2s): PASSED (reconciliation_ready_score=1, zero flags).\n\nV826 is preserved byte-for-byte in:\n- openspec/change-proposals/research-roadmap-v826-preserved-20261204.md\
    \ (sha256:6aba9d51f31fc7cfbb83b4f7f84eb75bac0b370a3ff96385088d9c92c11c5a7e)\n- openspec/change-proposals/research-roadmap-v826-queue-preserved-20261204.yaml\
    \ (sha256:3f26ab67f94fe5a50730b07cf65c8ff21a764f143d64ee1ae7892dda4f23e5e3)\n- openspec/change-proposals/v826-contract-inputs.json\
    \ (sha256:bd353f5c0f11f27c0361c643ada334efafd9e44b1b608ba7bd44cb1f279d5871)\n- openspec/change-proposals/v826-capstone-inputs.json\
    \ (sha256:5c2bc29d02e75ab13ecca7bf3a7521965d457bda1c87afb74a592fc869f90e65)\n\nRetained upstream pins to authenticate\
    \ without opening TEST300 labels:\n- Exp9763 authority: results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- Exp9763 public_roster.json (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1),\
    \ shard_a.json (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef), shard_b.json (sha256:51ec92c2d690d00adb3962940e973b5d23c72fc50cfca031304b4739e469269c),\
    \ shard_c.json (sha256:a1121f3ffd52ee4a8e7f35d12364ab045c01390d2d5fffb1046726381bd5a4e8), seal.json (sha256:ffb96064725ce2e067a40165a4c42ebdbca0667acb6d547d3ed6e06f098dba3e),\
    \ evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\n- Exp9774 runtime:\
    \ results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9777 Shard B: sha256:df74f867ba2b779cd129f493bbb40457566ad7c0b0d218ff7603c0a8f627fc33 | features: /home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9777_v826_halueval_logits_b/1796363538421221771/features.json\
    \ (sha256:a2d1e7ed14389803471a6a55c339c2900104f8bd41c95f2eddb6b53646c20ffa) | raw_pairs: /home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9777_v826_halueval_logits_b/1796363538421221771/raw-pairs.json\
    \ (sha256:4c1b8b2fd23d7780a93b34103edffca6a161ea31941b216d5dccceaa082c1563)\n- Exp9778 Shard C: sha256:93536446ae3f678a0d58eff48bb9241607c08e3abe7183161b1fd940c8e76fc4\
    \ | features: /home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9778_v826_halueval_logits_c/1796365166599808571/features.json\
    \ (sha256:ead834136cdf833ebbfbbbcfa48b842bfaf6d43a7a76487219ec4b53b33a9bfc) | raw_pairs: /home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9778_v826_halueval_logits_c/1796365166599808571/raw-pairs.json\
    \ (sha256:da118ddaa3daedcda481d29e9ae814a07fa12061ed487c29161c8c99d2baab51)\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v826_contract_evidence.py\
    \ and python/carnot/reporting/v826_contract.py (READ-ONLY proven read-only pattern with AST import inventory and monotonic\
    \ phase_timings_s)\n- openspec/change-proposals/v826-contract-inputs.json\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (READ-ONLY — DO NOT MODIFY THIS FILE!)\n- openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap.yaml\
    \ (activated V827 queue)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9785: Qualify the 11-task\
    \ V827 (2026.12.827) execution contract, isolate V780-V826 data-driven in v827-contract-inputs.json WITHOUT modifying\
    \ historical_contract_inputs.py, retain Exp9763 unopened cohort (v825_cohort_retained_score=1), retain Exp9774 qualified\
    \ L_pad=512 runtime (v826_runtime_retained_score=1), retain Exp9777 and Exp9778 Shards B/C (v826_shards_bc_retained_score=1),\
    \ and emit monotonic phase_timings_s under gate_policy = current_milestone_only_v1. Deliver results/experiment_9785_v827_contract.json.\n\
    1. CRITICAL NON-MUTATION RULE: Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any pre-existing\
    \ shared Python module. Create ONLY new V827-owned files:\n   - python/carnot/reporting/v827_contract_evidence.py\n  \
    \ - python/carnot/reporting/v827_contract.py\n   - scripts/experiments/experiment_9785_v827_contract.py\n   - tests/python/test_v827_contract_9785.py\n\
    \   - openspec/change-proposals/v827-contract-inputs.json\n   Define local test fixtures and use Python AST import inspection\
    \ (zero pre-existing importers).\n2. Isolate V780-V826 byte-for-byte in openspec/change-proposals/v827-contract-inputs.json,\
    \ read history.CAPSTONES[815] read-only, and authenticate V826 preserved design/queue, v826-contract-inputs.json, v826-capstone-inputs.json,\
    \ operational_retro_2026_12_826.json, and executed V826 artifacts (Exp9773-Exp9779, Exp9784) plus V825/V824/V823/V822\
    \ receipts.\n3. Directly retain four passed upstream assets without opening TEST300 labels:\n   - v825_cohort_retained_score=1:\
    \ authenticate all 7 Exp9763 pins by SHA256 and confirm Exp9764-Exp9770 and Exp9780-Exp9782 produced zero label-opening\
    \ audit artifacts.\n   - v826_runtime_retained_score=1: authenticate Exp9774 JSON, confirm pad512_runtime_ready_score==1,\
    \ dual_pass_isolation_ready_score==1, selected_rung_id==\"gpu1_fa_fp32_nographs_nb512\", and verify its runtime_reference_sidecar\
    \ SHA256.\n   - v826_shards_bc_retained_score=1: authenticate Exp9777 and Exp9778 JSONs, feature tables, raw-pair manifests,\
    \ and confirm both have logits_*_ready_score==1, item_count==300, raw_pair_archive_count==30, label_access_count==0, and\
    \ spot_check_max_abs_logit_error==0.0.\n4. Authenticate exact 11-task V827 parity between openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and activated research-roadmap.yaml (Exp9785-Exp9795) plus immutable upstream authorities (Exp9097, Exp9126, Exp9132,\
    \ Exp9633-Exp9635, Exp9687, V822-V826 receipts).\n5. Enforce gate_policy = current_milestone_only_v1: gate strictly on\
    \ V827-owned tests + direct importers (0 pre-existing), scoped ruff check/format, strict mypy, check_spec_coverage.py,\
    \ 100.0 percent owned statement coverage (zero exclusions), cold replay, and <10 MB primary JSON. Run older historical\
    \ shards afterward in a 600s non-blocking health_run (affects_gate=false).\nMODEL_SPECS: []. Requested inference_substrate_class:\
    \ no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, cargo\
    \ build, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds.\
    \ Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write\
    \ one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9785-* and\
    \ SCENARIO-REPORT-9785-* covering gate_policy = current_milestone_only_v1, read-only historical_contract_inputs.py, V826\
    \ preservation/retention, Exp9763/Exp9774/Exp9777/Exp9778 retention, AST importer checks, and monotonic phase_timings_s.\n\
    3. Verify historical_contract_inputs.py is unmodified. Implement the five V827-owned files in <=200-line chunks with zero\
    \ wall-clock test assertions. Add unit tests verifying OWNED excludes historical_contract_inputs.py, modified_modules()\
    \ isolates later tasks' new files, V780-V826 authenticate data-driven, all four retention scores verify exact pins without\
    \ opening TEST300 labels, and phase_timings_s is non-negative and monotonic.\n4. Run all gating checks first (owned pytest\
    \ with 100.0 percent statement coverage, zero pre-existing importers AST check, ruff check/format, strict mypy, spec coverage,\
    \ cold replay).\n5. Run the 600s time-limited non-blocking health_run over older historical/consumer shards and record\
    \ exact ran/passed/failed/timeouts lists and elapsed seconds in health_run.\n6. Offload bulky tables to hashed sidecars\
    \ so results/experiment_9785_v827_contract.json stays < 10,485,760 bytes. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py\
    \ --strict, publish atomically, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\
    \nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9785), milestone (2026.12.827), task_id (exp9785-contract), run_date, duration_s,\
    \ phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS\
    \ ([]), inference_substrate (cpu_v827_contract_qualification), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_contract or complete_disqualified_v827_contract.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score: integer 0/1.\n- replay_authority_ready_score:\
    \ integer 0/1.\n- v815_validation_retained_score: integer 0/1.\n- v819_parity_retained_score: integer 0/1.\n- v822_lineage_retained_score:\
    \ integer 0/1.\n- v823_lineage_retained_score: integer 0/1.\n- v824_lineage_retained_score: integer 0/1.\n- v825_lineage_retained_score:\
    \ integer 0/1.\n- v825_cohort_retained_score: integer 0/1.\n- v826_lineage_retained_score: integer 0/1.\n- v826_runtime_retained_score:\
    \ integer 0/1.\n- v826_shards_bc_retained_score: integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score:\
    \ integer 0/1.\n- online_methods_ready_score: integer 0/1.\n- historical_contract_inputs_unmodified (true), preserved_v826_reference,\
    \ retained_exp9763_reference, retained_exp9774_reference, retained_exp9777_reference, retained_exp9778_reference, rows,\
    \ per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9785_v827_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9786-halueval-logits-a
  title: 'Exp9786: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for retained Exp9763 HaluEval/general
    Shard A (items 0:300) with Exp9777/Exp9778 verifier_check rule and cross-run parity vs Exp9776'
  phase: 1
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9786_v827_halueval_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9785-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9785-contract
    artifact_field: v825_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp9785-contract
    artifact_field: v826_runtime_retained_score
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nRetained Exp9774 (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\
    \ qualified gpu1_fa_fp32_nographs_nb512 on GPU1 (flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1,\
    \ CUBLAS_WORKSPACE_CONFIG=:4096:8, pad_length=512, 0/200 canary glitches, 0.598s/fwd). Retained Exp9777 (Shard B 300:600)\
    \ and Exp9778 (Shard C 600:900) both passed cleanly (logits_b_ready_score=1, logits_c_ready_score=1). Exp9776 (Shard A\
    \ 0:300) failed solely because halueval_logits_a_9776.py:849 treated adversarial_verify.py exit_code==1 with max_severity==0\
    \ (one severity=\"info\" note on spot_check_max_abs_logit_error=0.0, zero warnings, zero criticals) as a failure instead\
    \ of applying verifier_check(result) like Exp9777 and Exp9778.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30).\
    \ This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates\
    \ and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/halueval_logits_b_9777.py\
    \ and scripts/experiments/experiment_9777_v826_halueval_logits_b.py (READ-ONLY — proven passing Shard B pattern WITH verifier_check!)\n\
    - results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n\
    - results/experiment_9776_v826_halueval_logits_a.json (sha256:4d23b4d6774147c748a066908faede90b361420fe776047be5f3d3de55c94ccf)\
    \ — for cross-run feature parity check ONLY\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9786: Collect\
    \ deterministic dual-pass (conditional E(response|query) + unconditional E(response_only)) L_pad=512 frozen Qwen3.8-27B\
    \ logits and exact Exp9763 float64 feature vectors for all 300 items in retained Exp9763 shard_a.json (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef),\
    \ archive 30 designated raw logit pairs (.npy, float32) for cold recomputation in Exp9788, run a 5-item end-of-shard determinism\
    \ spot-check (max_abs_logit_error == 0.0), verify cross-run feature parity against Exp9776's archived features (/home/ianblenke/github.com/ianblenke/carnot/results/raw/experiment_9776_v826_halueval_logits_a/1796362146861613694/features.json,\
    \ sha256:c389ef8e61e90fa3ee05decde6f7c19334406cf48fbca5c091177283b006e177), apply Exp9777/Exp9778's verifier_check(result)\
    \ gate (pass iff adversarial_verify JSON has max_severity == 0, zero warnings, zero criticals), and publish results/experiment_9786_v827_halueval_logits_a.json.\n\
    1. CRITICAL NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create\
    \ ONLY new V827-owned files:\n     - python/carnot/reporting/halueval_logits_a_9786.py\n     - scripts/experiments/experiment_9786_v827_halueval_logits_a.py\n\
    \     - tests/python/test_halueval_logits_a_9786.py\n   - NEVER open evaluator_labels.json (label_access_count == 0).\n\
    2. Authenticate Exp9785 contract, Exp9774 qualified_runtime_config_pad512, Exp9763 authority JSON, and shard_a.json (sha256:f2acbd5f92e89fd07ab54d711cca38d3d0680f586fb18f1eceb269780751aaef)\
    \ plus GGUF and libggml-*.so hashes before loading unsloth/Qwen3.8-27B-GGUF (Q4_K_M) under exclusive GpuLease on GPU1.\n\
    3. Run all 300 dual-pass items (600 live forwards, right-padded to L_pad=512, memory_clear before every forward, generated_tokens=0)\
    \ using the exact Exp9763 conditional/unconditional templates and float64 feature formulas. Archive every 10th item's\
    \ raw logit pair (30 pairs total) and checkpoint progress per item.\n4. Run 5-item end-of-shard determinism spot-checks\
    \ (selection_order 0, 60, 120, 180, 240; 10 forwards) asserting spot_check_max_abs_logit_error == 0.0.\n5. Cross-check\
    \ all 300 feature vectors against Exp9776's archived features.json and record cross_run_vs_exp9776_max_abs_diff (descriptive\
    \ proof of cross-milestone GPU1 reproducibility; assert <= 1e-12).\n6. Apply Exp9777/Exp9778's verifier_check(result)\
    \ for adversarial_verify.py: pass when loaded==True and max_severity==0 (zero warn/critical flags; info-only note on 0.0\
    \ spot-check error is expected and clean). Record monotonic phase_timings_s, runner_identity, concurrent_model_count=1,\
    \ and gpu_telemetry.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class: model_load_no_generation.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every call that can take minutes (model load, forward pass, benchmark, cargo build, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9786-* and SCENARIO-REPORT-9786-*.\n\
    3. Implement python/carnot/reporting/halueval_logits_a_9786.py, scripts/experiments/experiment_9786_v827_halueval_logits_a.py,\
    \ and tests/python/test_halueval_logits_a_9786.py in <=200-line chunks using local fixtures and AST import checks. Include\
    \ unit tests proving verifier_check passes max_severity==0 info-only output and rejects any warning/critical flag.\n4.\
    \ Run owned gating checks (pytest with 100.0 percent statement coverage, zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage).\n5. Run live GPU1 Shard A collection (600 forwards + 10 spot-check forwards, emitting flushed\
    \ progress every 25 items and before/after model load). Stop measurement by 3300s if needed.\n6. Run cold replay, adversarial_verify.py\
    \ (through verifier_check), verdict_row_consistency_lint.py --strict, and a 120s non-blocking health_run. Publish atomically\
    \ and reconcile ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9786), milestone (2026.12.827), task_id\
    \ (exp9786-halueval-logits-a), run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count (1), gpu_telemetry,\
    \ task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate (live_gpu_qwen38_27b_halueval_shard_a),\
    \ inference_substrate_class (model_load_no_generation), requested_inference_substrate_class (model_load_no_generation),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_halueval_logits_a\
    \ or complete_null_v827_halueval_logits_a.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- logits_a_ready_score:\
    \ integer 0/1.\n- execution_mode (single_pass), selected_rung_id (gpu1_fa_fp32_nographs_nb512), item_count (300), forward_count\
    \ (600), label_access_count (0), raw_pair_archive_count (30), spot_check_max_abs_logit_error (0.0), cross_run_vs_exp9776_max_abs_diff,\
    \ shard_feature_table_reference, raw_pair_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9786_v827_halueval_logits_a.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9787-victris-shiftjev-pause-d2d
  title: 'Exp9787: Advance Victris continuous self-learning (FR-11) to v28_exp9787 with SHIFT-JEV Certified Abstention & Gain-Gated
    Adaptation (2610.34329), Pause-and-Reflect Conformal Aggregation (2605.14098), D2D-CP (2611.06320), and 28-Gen Conformal
    Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9787_v827_victris_shiftjev_pause_d2d.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nIn V826, Exp9775 (results/experiment_9775_v826_victris_adversarial_shift_stream.json,\
    \ sha256:f237801645bd72c721f0f514831ce5c150c2be3cf3aa947a4ef189c3776882e3, 149.8s) passed victris_v27_ready_score=1 (verdict_class=null\
    \ offline, max_tick_ms=0.975 <= 1000ms, 27 archive generations v1_exp9258..v27_exp9775, 100.0 percent coverage).\n\nV827's\
    \ 2026-12-04 arXiv scan surfaced three new conformal continual-learning and abstention methods recorded in research-references.md:\n\
    1. SHIFT-JEV (arXiv:2610.34329, Saeed et al., Oct 2026): Learn-then-Test certified abstention thresholds + drift/label-prior\
    \ shift detectors + an expected-gain gate for continual updates that blocks catastrophic forgetting on prior regimes.\n\
    2. Pause and Reflect: Conformal Aggregation for Chain-of-Thought Reasoning (arXiv:2605.14098, Gu et al., NeurIPS 2026):\
    \ replaces majority voting with weighted score aggregation plus conformal risk control to bound the finite-sample confident-error\
    \ rate, formalized via score separability.\n3. Conformal Prediction for Distribution-to-Distribution Regression (arXiv:2611.06320,\
    \ Tran et al., Nov 2026): adaptive conformal calibration over distribution-valued inputs and outputs across shifting regimes.\n\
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
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/adversarial_shift_stream_9775.py (READ-ONLY\
    \ — do NOT modify!)\n- results/experiment_9775_v826_victris_adversarial_shift_stream.json (sha256:f237801645bd72c721f0f514831ce5c150c2be3cf3aa947a4ef189c3776882e3)\n\
    - openspec/capabilities/victris-energy-bot/spec.md\n\nTASK:\n\nExp9787: Advance Victris FR-11 continuous self-learning\
    \ from v27_exp9775 to v28_exp9787 without modifying any pre-existing Victris file, integrating SHIFT-JEV certified abstention\
    \ & gain-gated continual adaptation (2610.34329), Pause-and-Reflect conformal score aggregation (2605.14098), D2D-CP distribution-to-distribution\
    \ conformal calibration (2611.06320), and 28-generation Conformal Elo under the external Victris 1000 ms reply budget\
    \ gate only. Deliver results/experiment_9787_v827_victris_shiftjev_pause_d2d.json.\n1. CRITICAL NON-MUTATION RULE: Do\
    \ NOT modify any pre-existing Victris or reporting file. Create ONLY new V827-owned files:\n   - python/carnot/victris/shiftjev_pause_d2d_9787.py\n\
    \   - scripts/experiments/experiment_9787_v827_victris_shiftjev_pause_d2d.py\n   - tests/python/test_victris_shiftjev_pause_d2d_9787.py\n\
    \   Use AST import inspection (zero pre-existing importers) and local test fixtures.\n2. Authenticate Exp9775 (sha256:f237801645bd72c721f0f514831ce5c150c2be3cf3aa947a4ef189c3776882e3)\
    \ and preserve the 27-generation archive lineage (v1_exp9258..v27_exp9775) plus new generation v28_exp9787 (28 generations\
    \ total).\n3. Implement and mathematically qualify on CPU across multi-seed deterministic streams:\n   - ShiftJevGainGatedAdapter\
    \ (2610.34329): combines Learn-then-Test abstention threshold certification, label-prior/drift shift detection, and an\
    \ expected-gain update gate that accepts genuine shift-improving updates while rejecting forgetting-inducing updates across\
    \ held-out prior-regime memory.\n   - PauseReflectConformalAggregator (2605.14098): computes weighted candidate-trajectory\
    \ score aggregation + conformal confident-error control and measures score separability vs unweighted majority vote.\n\
    \   - DistributionToDistributionConformal (2611.06320): calibrates quantile radii over empirical move-score distributions\
    \ across multi-regime shifts and audits empirical coverage vs nominal target.\n4. Keep ONLY the external Victris 1000\
    \ ms reply budget (within_1000ms_budget=true, max_tick_ms <= 1000.0) as a timing gate; report internal tick timings as\
    \ measurements only (no <5ms test assertions).\n5. Preserve honest offline boundaries: if arena-sim is not installed,\
    \ record arena_sim_installed=false, arena_strength_established=false, heldout_matches_played=0, verdict_class=\"null\"\
    , honest_verdict=\"complete_null_victris_v28_shiftjev_pause_d2d\", and victris_v28_ready_score=1.\nMODEL_SPECS: []. Requested\
    \ inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line\
    \ (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load, forward\
    \ pass, benchmark, cargo build, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap\
    \ stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between\
    \ tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/victris-energy-bot/spec.md\
    \ with REQ-VICTRIS-9787-* and SCENARIO-VICTRIS-9787-*.\n3. Implement python/carnot/victris/shiftjev_pause_d2d_9787.py,\
    \ scripts/experiments/experiment_9787_v827_victris_shiftjev_pause_d2d.py, and tests/python/test_victris_shiftjev_pause_d2d_9787.py\
    \ in <=200-line chunks with zero internal wall-clock test assertions.\n4. Run owned gating checks (pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage, cold replay).\n5. Run\
    \ the experiment script to produce all per-stream rows (shiftjev_rows, pause_reflect_rows, d2d_rows, fixture_utility_rows,\
    \ rows, per_unit_rows), 28-generation Conformal Elo, and a 120s non-blocking health_run.\n6. Run scripts/adversarial_verify.py\
    \ and scripts/verdict_row_consistency_lint.py --strict, publish atomically, and reconcile openspec/, _bmad/traceability.md,\
    \ ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9787), milestone (2026.12.827),\
    \ task_id (exp9787-victris-shiftjev-pause-d2d), run_date, duration_s, phase_timings_s, runner_identity, task_classification\
    \ (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_victris_v28_offline),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_null_victris_v28_shiftjev_pause_d2d\
    \ or complete_positive_victris_v28_shiftjev_pause_d2d or complete_disqualified_victris_v28_shiftjev_pause_d2d.\n- verdict_class:\
    \ null | positive | disqualified | blocked | partial.\n- victris_v28_ready_score: integer 0/1.\n- archive_versions (28\
    \ entries v1_exp9258..v28_exp9787), arena_sim_installed, arena_strength_established, heldout_matches_played, within_1000ms_budget,\
    \ max_tick_ms, shiftjev_gain_gate_2610_34329, pause_reflect_conformal_2605_14098, d2d_conformal_2611_06320, conformal_elo_summary,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9787_v827_victris_shiftjev_pause_d2d.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9788-halueval-admission
  title: 'Exp9788: Admit all 900 unexposed HaluEval/general dual-pass items (Exp9786 Shard A + retained Exp9777 Shard B +
    retained Exp9778 Shard C), cold-recompute all 90 archived raw logit pairs (diff<=1e-12), and publish unified static and
    online views without opening labels'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9788_v827_halueval_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9786-halueval-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9785-contract
    artifact_field: v826_shards_bc_retained_score
    op: ==
    value: 1
  - upstream: exp9785-contract
    artifact_field: v825_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9786 collected clean Shard A (items 0:300), and Exp9785 retained\
    \ authenticated Exp9777 Shard B (items 300:600, sha256:df74f867ba2b779cd129f493bbb40457566ad7c0b0d218ff7603c0a8f627fc33)\
    \ and Exp9778 Shard C (items 600:900, sha256:93536446ae3f678a0d58eff48bb9241607c08e3abe7183161b1fd940c8e76fc4), all executed\
    \ under identical Exp9774 gpu1_fa_fp32_nographs_nb512 runtime with zero label access. Now admit all 900 items and cold-recompute\
    \ all 90 archived raw logit pairs strictly before any training or label inspection.\n\nVALIDATION GATE POLICY (operator\
    \ decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a\
    \ reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on\
    \ checks of the code that this milestone creates or changes. Those checks include every existing test that imports a changed\
    \ module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer\
    \ shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks, with\
    \ a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health run\
    \ result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n- results/experiment_9786_v827_halueval_logits_a.json\n- results/experiment_9777_v826_halueval_logits_b.json\
    \ (sha256:df74f867ba2b779cd129f493bbb40457566ad7c0b0d218ff7603c0a8f627fc33)\n- results/experiment_9778_v826_halueval_logits_c.json\
    \ (sha256:93536446ae3f678a0d58eff48bb9241607c08e3abe7183161b1fd940c8e76fc4)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- scripts/experiments/experiment_9754_v824_ragtruth_admission.py\
    \ (READ-ONLY proven admission pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9788: Admit\
    \ the complete 900-item unexposed HaluEval/general dual-pass dataset (Exp9786 Shard A + retained Exp9777 Shard B + retained\
    \ Exp9778 Shard C), verify uniform Exp9774 runtime provenance across all three shards, cold-recompute all 90 archived\
    \ raw logit pairs (30 per shard) directly from raw float32 .npy tensors in float64 asserting max_abs_recompute_diff <=\
    \ 1e-12, and publish hashed unified static (TRAIN450/CAL150/TEST300) and online (STREAM450 length-ordered 15 blocks of\
    \ 30) feature views strictly without opening evaluator_labels.json. Deliver results/experiment_9788_v827_halueval_admission.json.\n\
    1. CRITICAL NON-MUTATION & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create\
    \ ONLY new V827-owned files:\n     - python/carnot/reporting/halueval_admission_9788.py\n     - scripts/experiments/experiment_9788_v827_halueval_admission.py\n\
    \     - tests/python/test_halueval_admission_9788.py\n   - NEVER open evaluator_labels.json (label_access_count == 0).\n\
    2. Authenticate Exp9763 public_roster.json (sha256:ec46a1e32787d9c4c35fd0218159ec831aeb929a4c385e5889a3eb596e78d7f1),\
    \ Exp9774 (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7), Exp9786, Exp9777, and Exp9778 by\
    \ SHA256. Verify exact 900-item coverage (zero duplicates, zero missing selection_order 0..899), uniform gpu1_fa_fp32_nographs_nb512\
    \ runtime config, and zero NaN/Inf features.\n3. Cold-recompute all 90 archived raw logit pairs (30 from Exp9786 + 30\
    \ from Exp9777 + 30 from Exp9778) directly from raw .npy tensors using the exact Exp9763 feature formulas in float64,\
    \ verifying max_abs_recompute_diff <= 1e-12 across all 90 pairs (record all 90 pair diffs in rows/per_unit_rows).\n4.\
    \ Publish hashed sidecars: static_feature_view_reference (TRAIN450, CAL150, TEST300 splits matching Exp9763 seal.json\
    \ roles, zero labels) and online_stream_view_reference (length-sorted STREAM450 split into 15 blocks of 30 items plus\
    \ sealed TEST300 feature matrix, zero labels).\n5. Keep primary JSON < 10 MB via hashed sidecars, emit monotonic phase_timings_s\
    \ and runner_identity, and verify adversarial_verify.py via max_severity==0 (zero warn/critical flags).\nMODEL_SPECS:\
    \ []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed\
    \ progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model\
    \ load, forward pass, benchmark, cargo build, or subprocess), and inside any long loop with a 60-second heartbeat so every\
    \ silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message\
    \ between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9788-* and SCENARIO-REPORT-9788-*.\n3. Implement python/carnot/reporting/halueval_admission_9788.py,\
    \ scripts/experiments/experiment_9788_v827_halueval_admission.py, and tests/python/test_halueval_admission_9788.py in\
    \ <=200-line chunks with local fixtures and AST import checks.\n4. Run owned gating checks (pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage).\n5. Run the admission\
    \ and 90-pair cold recompute script, emitting progress every 10 raw pairs.\n6. Run cold replay, scripts/adversarial_verify.py,\
    \ scripts/verdict_row_consistency_lint.py --strict, and a 120s non-blocking health_run. Publish atomically and reconcile\
    \ ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9788), milestone (2026.12.827), task_id (exp9788-halueval-admission),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum,\
    \ MODEL_SPECS ([]), inference_substrate (cpu_halueval_admission_v827), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_halueval_admission or complete_null_v827_halueval_admission.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- admission_ready_score: integer 0/1.\n- admitted_question_count\
    \ (900), admitted_response_count (900), designated_raw_pair_count (90), max_abs_recompute_diff, label_access_count (0),\
    \ static_feature_view_reference, online_stream_view_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9788_v827_halueval_admission.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9789-prospective-contrastive-energy
  title: 'Exp9789: Fit and seal 8 prospective calibrated arms on admitted HaluEval/general TRAIN450/CAL150 (primary localized_contrastive_energy,
    fair probability_length_rich, controls, KAN-TSL 2503.01195, SVGP-KAN 2512.05306, Pause-and-Reflect 2605.14098 separability)
    strictly before TEST300 label access'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9789_v827_prospective_contrastive_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9788-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9785-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9788 admitted all 900 unexposed HaluEval/general dual-pass\
    \ items and verified 90/90 raw logit pairs within 1e-12. Now fulfill CLAUDE.md's Energy-Based Calibrated-Decision Training\
    \ Floor by training and calibrating all 8 pre-registered static arms strictly on TRAIN450 and CAL150 and sealing their\
    \ TEST300 predictions BEFORE Exp9791 opens TEST300 labels.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9788_v827_halueval_admission.json\
    \ (static_feature_view_reference)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da,\
    \ exact preregistered_protocol arm feature lists and calibration rules)\n- scripts/experiments/experiment_9755_v824_prospective_static_energy.py\
    \ (READ-ONLY proven static fitting & sealing pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\n\
    Exp9789: Fit and calibrate 8 prospective arms strictly on HaluEval/general TRAIN450 and CAL150 labels (NEVER touching\
    \ TEST300 labels), seal all TEST300 predicted probabilities and accept/reject/abstain decisions into hashed prediction_seal_reference,\
    \ export explicit float64 linear and KAN-TSL head weights into fitted_heads_reference (for Exp9792 GPU cost and Exp9793\
    \ Rust parity), log 2611.02856 KAN-vs-linear complexity telemetry and 2605.14098 Pause-and-Reflect score-separability\
    \ diagnostics on CAL150, and publish results/experiment_9789_v827_prospective_contrastive_energy.json.\n1. CRITICAL NON-MUTATION\
    \ & LABEL-ISOLATION RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V827-owned files:\n\
    \     - python/carnot/reporting/prospective_contrastive_energy_9789.py\n     - scripts/experiments/experiment_9789_v827_prospective_contrastive_energy.py\n\
    \     - tests/python/test_prospective_contrastive_energy_9789.py\n   - Access ONLY TRAIN450 and CAL150 entries from evaluator_labels.json;\
    \ verify test300_labels_accessed == False and label_access_roles == [\"TRAIN450\", \"CAL150\"].\n2. Fit and calibrate\
    \ all 8 arms with deterministic seed=9763 and exact Exp9763 feature specifications:\n   - Primary arm: localized_contrastive_energy\
    \ (16 features: conditional + context-contrastive delta-energy + worst-window/tail localization features).\n   - Fair\
    \ matched control: probability_length_rich (14 features: rich conditional/contrastive probability, entropy, tail-NLL,\
    \ and length statistics).\n   - Donor control: energy_donor (same 16 features fit on deterministic label-permuted TRAIN450\
    \ donor labels).\n   - Legacy raw energy control: legacy_raw_energy (4 unlocalized binary Gibbs energy features).\n  \
    \ - Combined arm: combined_rich (localized_contrastive_energy + probability_length_rich).\n   - Prevalence baseline: prevalence\
    \ (constant TRAIN450 base rate).\n   - Secondary KAN arms: kan_tsl_energy (1D-KAN Temperature-Scaled Loss per arXiv:2503.01195\
    \ on localized_contrastive_energy) and svgp_kan_energy (sparse variational GP / RBF-spline KAN calibration per arXiv:2512.05306).\n\
    3. Calibrate temperature / isotonic-safe monotonic calibration and selective accept/reject/abstain thresholds strictly\
    \ on CAL150. Record TRAIN450/CAL150 AUROC, Brier, ECE, 2611.02856 parameter-count/complexity comparison, and 2605.14098\
    \ CAL150 score-separability statistics.\n4. Export exact float64 JSON head parameters (feature names, standardization\
    \ mean/std, linear weights/bias, temperature, KAN-TSL knot vector/spline coefficients, accept/reject thresholds) in fitted_heads_reference\
    \ so Exp9792 and Exp9793 can load them by SHA256 without importing Exp9789 Python code.\n5. Seal all 8 arms' TEST300 predictions\
    \ (300 items x 8 arms, probabilities + typed decisions) in prediction_seal_reference with SHA256 binding before publication.\n\
    MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit\
    \ a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take\
    \ minutes (model load, forward pass, benchmark, cargo build, or subprocess), and inside any long loop with a 60-second\
    \ heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines\
    \ with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9789-* and SCENARIO-REPORT-9789-*.\n3. Implement python/carnot/reporting/prospective_contrastive_energy_9789.py,\
    \ scripts/experiments/experiment_9789_v827_prospective_contrastive_energy.py, and tests/python/test_prospective_contrastive_energy_9789.py\
    \ in <=200-line chunks using local fixtures and AST import checks. Include unit tests proving TEST300 labels are never\
    \ read and fitted head JSON reproduces Python probabilities within 1e-12.\n4. Run owned gating checks (pytest with 100.0\
    \ percent statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage).\n5. Execute\
    \ static training, CAL150 calibration, and TEST300 prediction sealing.\n6. Run cold replay, scripts/adversarial_verify.py,\
    \ scripts/verdict_row_consistency_lint.py --strict, and a 120s non-blocking health_run. Publish atomically and reconcile\
    \ ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9789), milestone (2026.12.827), task_id (exp9789-prospective-contrastive-energy),\
    \ run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only), random_seed (9763), reproducibility_checksum,\
    \ MODEL_SPECS ([]), inference_substrate (cpu_prospective_contrastive_energy_v827), inference_substrate_class (no_model_load),\
    \ generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with\
    \ ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_prospective_static\
    \ or complete_null_v827_prospective_static.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- static_predictions_ready_score:\
    \ integer 0/1.\n- primary_arm (localized_contrastive_energy), test300_labels_accessed (false), label_access_roles, train_cal_diagnostics,\
    \ kan_vs_linear_summary_2611_02856, pause_reflect_separability_2605_14098, fitted_heads_reference, prediction_seal_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9789_v827_prospective_contrastive_energy.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9790-shifted-stream-self-learning
  title: 'Exp9790: Run cross-domain shifted FR-11 continuous self-learning (V824 RAGTruth prior -> HaluEval/general STREAM450,
    15 delayed blocks) with real E2E-020 exit-73 crash recovery and non-interfering SHIFT-JEV (2610.34329), Pause-and-Reflect
    (2605.14098), D2D-CP (2611.06320), and V826/V825 shadows'
  phase: 2
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9790_v827_shifted_stream_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9788-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9785-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9788 published the admitted 900-item HaluEval/general online\
    \ stream view (length-sorted STREAM450 across 15 blocks of 30 items plus sealed TEST300 features). Now test FR-11 autonomous\
    \ continuous self-learning under genuine cross-domain shift (V824 RAGTruth prior -> HaluEval/general STREAM450), verifying\
    \ durable E2E-020 exit-73 crash recovery and non-interfering V827/V826/V825 conformal shadows strictly before opening\
    \ TEST300 labels.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include\
    \ every existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9788_v827_halueval_admission.json (online_stream_view_reference)\n\
    - results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n\
    - results/experiment_9755_v824_prospective_static_energy.json (for V824 RAGTruth cross-domain prior baseline if present;\
    \ inspect on disk and pin exact SHA256)\n- scripts/experiments/experiment_9756_v824_lowdim_delayed_learning.py (READ-ONLY\
    \ proven isolated online learning + real exit-73 crash recovery pattern)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9790: Execute cross-domain shifted FR-11 continuous self-learning across 15 delayed-label length-shifted\
    \ blocks (STREAM450 = 450 items, 30 per block, label release strictly after whole-block prediction) using CAL150 guard\
    \ acceptance and fixed block-14 snapshot selection (no best-snapshot cherry-picking), verify real fresh-subprocess E2E-020\
    \ crash recovery at exit code 73 with exact 0.0 resume parity, log non-interfering V827 (SHIFT-JEV 2610.34329 expected-gain\
    \ gate, Pause-and-Reflect 2605.14098, D2D-CP 2611.06320) + V826 (2611.28579, 2610.28937, 2610.27740) + V825 shadows, seal\
    \ fixed block-14 TEST300 predictions strictly without opening TEST300 labels, and publish results/experiment_9790_v827_shifted_stream_self_learning.json.\n\
    1. CRITICAL NON-MUTATION, ISOLATION & LABEL RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create\
    \ ONLY new V827-owned files:\n     - python/carnot/reporting/shifted_stream_self_learning_9790.py\n     - scripts/experiments/experiment_9790_v827_shifted_stream_self_learning.py\n\
    \     - tests/python/test_shifted_stream_self_learning_9790.py\n   - NEVER import Exp9789 Python modules (own cohort/decision\
    \ helpers locally so zero-external-importer gates remain green!).\n   - Access ONLY STREAM450/CAL150 labels; verify test300_labels_accessed\
    \ == False.\n2. Online Arms (all initialized from the deterministic cross-domain RAGTruth prior parameters, adapted strictly\
    \ on delayed STREAM450 blocks 0..14 with CAL150 non-regression guard):\n   - adaptive_localized_energy (low-dim regularized\
    \ update over localized_contrastive_energy)\n   - energy_scale_bias (2-parameter scale + bias affine recalibration)\n\
    \   - promptshift_weighted_energy (importance-weighted low-dim recalibration under length/domain shift)\n   - frozen_ragtruth_prior\
    \ (unchanged cross-domain prior control)\n   - donor_label_energy (delayed-label permuted donor control)\n   - legacy_exp9132_57col\
    \ (legacy high-dim control baseline)\n3. Real E2E-020 Crash Recovery Qualification: spawn a real fresh subprocess that\
    \ simulates a hard crash (os._exit(73)) mid-stream after block 7 durable state commit, resume in a second fresh subprocess,\
    \ and assert e2e_020_exit_code == 73 and e2e_020_resume_max_abs_diff == 0.0 against uninterrupted execution across all\
    \ blocks 0..14 and TEST300 predictions.\n4. Non-Interfering Conformal Shadows (never alter primary arm weights or CAL150\
    \ gate):\n   - v827_shadows: SHIFT-JEV (2610.34329) expected-gain gate & drift detector, Pause-and-Reflect (2605.14098)\
    \ confident-error tracker, D2D-CP (2611.06320) block-distribution radius tracker.\n   - v826_shadows: 2611.28579, 2610.28937,\
    \ 2610.27740.\n   - v825_shadows: 2606.15953, 2607.26577, 2611.21542.\n5. Export fixed block-14 online head weights in\
    \ fitted_online_heads_reference and sealed TEST300 predictions in online_prediction_seal_reference.\nMODEL_SPECS: [].\
    \ Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress\
    \ line (`print(..., flush=True)`) at each phase boundary, before and after every call that can take minutes (model load,\
    \ forward pass, benchmark, cargo build, or subprocess), and inside any long loop with a 60-second heartbeat so every silence\
    \ gap stays below 600 seconds. Write any file over 200 lines in chunks of at most 200 lines with a progress message between\
    \ tool calls. Never write one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md\
    \ with REQ-REPORT-9790-* and SCENARIO-REPORT-9790-*.\n3. Implement python/carnot/reporting/shifted_stream_self_learning_9790.py,\
    \ scripts/experiments/experiment_9790_v827_shifted_stream_self_learning.py, and tests/python/test_shifted_stream_self_learning_9790.py\
    \ in <=200-line chunks using local fixtures and AST import checks.\n4. Run owned gating checks (pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage).\n5. Run shifted stream\
    \ adaptation, real E2E-020 exit-73 crash-and-resume subprocess verification, shadow computations, and TEST300 prediction\
    \ sealing.\n6. Run cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py --strict, and a\
    \ 120s non-blocking health_run. Publish atomically and reconcile ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id\
    \ (9790), milestone (2026.12.827), task_id (exp9790-shifted-stream-self-learning), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed (9763), reproducibility_checksum, MODEL_SPECS ([]),\
    \ inference_substrate (cpu_shifted_stream_self_learning_v827), inference_substrate_class (no_model_load), generated_tokens\
    \ (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed,\
    \ failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_shifted_learning or complete_null_v827_shifted_learning.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- online_predictions_ready_score: integer 0/1.\n\
    - test300_labels_accessed (false), label_access_roles, e2e_020_recovery_passed (true), e2e_020_exit_code (73), e2e_020_resume_max_abs_diff\
    \ (0.0), block_acceptance_summary, v827_shadows, v826_shadows, v825_shadows, fitted_online_heads_reference, online_prediction_seal_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9790_v827_shifted_stream_self_learning.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9791-prospective-decision-audit
  title: 'Exp9791: Authenticate Exp9789/Exp9790 prediction seals, open retained Exp9763 HaluEval/general TEST300 labels once
    (N=300, 10,000 paired bootstrap draws, seed=9763), audit localized_contrastive_energy and cross-domain self-learning,
    and compute 2606.29054 CRC feasibility phase diagram'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9791_v827_prospective_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9788-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9789-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9790-shifted-stream-self-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nExp9789 and Exp9790 sealed all static and fixed-block-14 online\
    \ predictions for all 300 unexposed HaluEval/general TEST300 queries strictly before any TEST300 label access. Now execute\
    \ the one-shot prospective audit against retained Exp9763 evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\
    \ to test the November 7 north star (GAP-ORACLE-DISTINCT) honestly with zero retuning.\n\nVALIDATION GATE POLICY (operator\
    \ decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a\
    \ reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on\
    \ checks of the code that this milestone creates or changes. Those checks include every existing test that imports a changed\
    \ module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer\
    \ shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks, with\
    \ a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health run\
    \ result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n- results/experiment_9763_v825_halueval_general_cohort_authority.json (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da,\
    \ exact preregistered_protocol acceptance rules)\n- results/experiment_9788_v827_halueval_admission.json\n- results/experiment_9789_v827_prospective_contrastive_energy.json\
    \ (prediction_seal_reference)\n- results/experiment_9790_v827_shifted_stream_self_learning.json (online_prediction_seal_reference)\n\
    - scripts/experiments/experiment_9757_v824_prospective_decision_audit.py (READ-ONLY proven one-shot bootstrap audit pattern)\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9791: Authenticate Exp9789 prediction_seal_reference\
    \ and Exp9790 online_prediction_seal_reference FIRST, then open retained Exp9763 evaluator_labels.json (sha256:0c85c57c8007e674ce0b3c2206063903240594a5d067b295026595037cda0889)\
    \ once for TEST300 (N=300 independent queries), run the exact pre-registered 10,000-draw paired bootstrap (seed=9763,\
    \ tail=0.025, redraw single-class draws, shared draws across arms), emit honest scientific verdicts without retuning,\
    \ compute length-tertile slices and all 300 per-unit rows, compute the 2606.29054 CRC feasibility phase diagram (Hoeffding,\
    \ empirical Bernstein, betting e-CRC), and log V827/V826 shadows plus deferred reference leads. Deliver results/experiment_9791_v827_prospective_decision_audit.json.\n\
    1. CRITICAL NON-MUTATION & ONE-SHOT RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new\
    \ V827-owned files:\n     - python/carnot/reporting/prospective_audit_9791.py\n     - scripts/experiments/experiment_9791_v827_prospective_decision_audit.py\n\
    \     - tests/python/test_prospective_audit_9791.py\n   - Do NOT import Exp9789 or Exp9790 Python modules (read their\
    \ sealed JSON artifacts by SHA256 only!).\n   - NEVER retune any model weight, threshold, or temperature after opening\
    \ TEST300 labels.\n2. Exact Pre-Registered Static Hypothesis Test (per Exp9763 preregistered_protocol):\n   - Compare\
    \ primary localized_contrastive_energy against fair matched probability_length_rich AND energy_donor on TEST300 (N=300,\
    \ 10,000 paired bootstrap draws, seed=9763, quantile [0.025, 0.975]).\n   - Set prospective_energy_increment_score=1 iff\
    \ localized_contrastive_energy beats probability_length_rich with lower 95 percent CI > 0 on BOTH AUROC gain and Brier\
    \ reduction AND accepted-risk <= control accepted-risk (with non-zero accepted set).\n   - Set independent_generalization_score=1\
    \ iff prospective_energy_increment_score==1 AND localized_contrastive_energy also beats energy_donor under the same pre-registered\
    \ bounds.\n   - Report all 8 static arms' metrics (AUROC, Brier, ECE, accepted_rate, accepted_risk, selective_accuracy),\
    \ including secondary kan_tsl_energy and svgp_kan_energy.\n3. Cross-Domain Shifted Continuous Self-Learning Audit (Exp9790\
    \ block-14 fixed snapshot):\n   - Compare adaptive_localized_energy, energy_scale_bias, and promptshift_weighted_energy\
    \ against frozen_ragtruth_prior and donor_label_energy under the same 10,000-draw paired bootstrap (seed=9763). Set shifted_learning_signal_score=1\
    \ iff the primary online arm beats both frozen_ragtruth_prior and donor_label_energy with positive lower 95 percent CI\
    \ bounds and non-increasing accepted risk.\n4. Descriptive Diagnostics (never alter primary gates):\n   - Length-tertile\
    \ slices (short, medium, long response buckets) and all 300 per-unit rows (rows, per_unit_rows) carrying ground-truth\
    \ label and per-arm probabilities/decisions so verdict_row_consistency_lint.py --strict can independently verify every\
    \ headline.\n   - 2606.29054 CRC feasibility phase diagram across Hoeffding, empirical Bernstein, and betting e-CRC bounds\
    \ on TEST300.\n   - V827/V826 shadow summaries (SHIFT-JEV 2610.34329, Pause-and-Reflect 2605.14098, D2D-CP 2611.06320,\
    \ 2611.28579, 2610.28937, 2610.27740) and deferred reference leads (2608.14569, 2604.19669, 2603.27403, 2606.19404, 2508.14496,\
    \ 2611.21384, 2611.10738, 2611.10335, 2603.24704).\n5. Honest verdict: set audit_complete_score=1 when all seals authenticate\
    \ and all audits complete cleanly; set verdict_class=\"positive\" only if independent_generalization_score==1 or shifted_learning_signal_score==1,\
    \ otherwise verdict_class=\"null\" with honest_verdict=\"complete_null_v827_decision_audit\" (a measured null is a valid\
    \ scientific finding!).\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\n\
    CONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, cargo build, or subprocess), and inside any long\
    \ loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks\
    \ of at most 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update\
    \ openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9791-* and SCENARIO-REPORT-9791-*.\n3. Implement python/carnot/reporting/prospective_audit_9791.py,\
    \ scripts/experiments/experiment_9791_v827_prospective_decision_audit.py, and tests/python/test_prospective_audit_9791.py\
    \ in <=200-line chunks using local fixtures and AST import checks.\n4. Run owned gating checks (pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage).\n5. Authenticate seals,\
    \ open TEST300 labels once, execute the 10,000-draw paired bootstrap and diagnostics, and write the artifact.\n6. Run\
    \ cold replay, scripts/adversarial_verify.py, scripts/verdict_row_consistency_lint.py --strict, and a 120s non-blocking\
    \ health_run. Publish atomically and reconcile ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9791), milestone\
    \ (2026.12.827), task_id (exp9791-prospective-decision-audit), run_date, duration_s, phase_timings_s, runner_identity,\
    \ task_classification (synthesis_only), random_seed (9763), reproducibility_checksum, MODEL_SPECS ([]), inference_substrate\
    \ (cpu_prospective_decision_audit_v827), inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle\
    \ (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s,\
    \ affects_gate=false.\n- honest_verdict: complete_positive_v827_decision_audit or complete_null_v827_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- audit_complete_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- independent_generalization_score: integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- seals_authenticated_before_label_open\
    \ (true), test_sample_size (300), bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts, online_arm_metrics,\
    \ online_bootstrap_contrasts, length_tertile_slices, crc_feasibility_phase_2606_29054, v827_shadows_summary, deferred_reference_leads,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9791_v827_prospective_decision_audit.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9792-complete-cost
  title: 'Exp9792: Benchmark native flash_attn=True L_pad=512 complete-service cost across 3 fresh GPU1 processes (100 sealed
    TEST300 items, 0.0 drift, 100 percent native-head parity), measure adaptation and V827 guard overhead, compute Amdahl
    ceilings, and map external hardware leads'
  phase: 3
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 25
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9792_v827_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9785-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9789-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9790-shifted-stream-self-learning
    artifact_field: online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nRetained Exp9774 (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\
    \ qualified gpu1_fa_fp32_nographs_nb512 on GPU1, and Exp9789/Exp9790 produced V827's native flash_attn=True static and\
    \ block-14 online heads plus sealed TEST300 predictions. Close service_cost_ready_score=1 cleanly against V827's own native\
    \ heads (never comparing against V822 flash_attn=False expected probabilities) with zero SUBSTRATE_CLASS_MISMATCH flags.\n\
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
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - results/experiment_9789_v827_prospective_contrastive_energy.json (fitted_heads_reference, prediction_seal_reference)\n\
    - results/experiment_9790_v827_shifted_stream_self_learning.json (fitted_online_heads_reference, online_prediction_seal_reference)\n\
    - python/carnot/reporting/complete_cost_v824.py and scripts/experiments/experiment_9758_v824_complete_cost.py (READ-ONLY\
    \ proven 3-process cost benchmark pattern)\n- openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9792: Benchmark\
    \ end-to-end dual-pass L_pad=512 service cost across 3 fresh GPU1 processes on the first 100 TEST300 queries (100 items\
    \ x 2 passes x 3 processes = 600 live forwards) against V827's own native flash_attn=True heads (Exp9789 static primary\
    \ + Exp9790 block-14 online primary), proving max_cross_process_prob_diff == 0.0 and 100 percent exact expected-probability\
    \ match within 1e-6 (service_cost_ready_score=1), measuring durable adaptation and V827 (SHIFT-JEV 2610.34329, Pause-and-Reflect\
    \ 2605.14098, D2D-CP 2611.06320) guard overhead, computing Amdahl ceilings 1/(1-f), and mapping verified V827 external\
    \ hardware and Rust/JAX solver leads. Deliver results/experiment_9792_v827_complete_cost.json.\n1. CRITICAL NON-MUTATION\
    \ RULE: Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V827-owned files:\n   - python/carnot/reporting/complete_cost_v827.py\n\
    \   - python/carnot/reporting/complete_cost_worker_v827.py\n   - scripts/experiments/experiment_9792_v827_complete_cost.py\n\
    \   - tests/python/test_complete_cost_v827_9792.py\n   Do NOT import Exp9789/Exp9790 modules directly — load their sealed\
    \ head and prediction JSONs by SHA256.\n2. Live 3-Process GPU1 Benchmark (under exclusive GpuLease, retained Exp9774 gpu1_fa_fp32_nographs_nb512\
    \ config, generated_tokens=0):\n   - Spawn 3 fresh worker subprocesses sequentially on GPU1. Each loads unsloth/Qwen3.8-27B-GGUF\
    \ (Q4_K_M), runs conditional + unconditional L_pad=512 forwards for the first 100 TEST300 queries (200 forwards/process,\
    \ 600 total), scores them with Exp9789's native static head and Exp9790's native block-14 online head, and records cold\
    \ load, uncached forward, feature extraction, and head-scoring wall times (reported measurements only; never pass/fail\
    \ gates).\n   - Assert max_cross_process_prob_diff == 0.0 across all 3 processes and exact_expected_match_rate == 1.0\
    \ (100/100 items match sealed Exp9789/Exp9790 probabilities within 1e-6).\n   - Use honest live verdict naming (complete_positive_v827_complete_cost\
    \ or complete_null_v827_complete_cost; NEVER emit complete_blocked_* after live GPU runs to prevent SUBSTRATE_CLASS_MISMATCH)\
    \ and apply Exp9777/Exp9778's verifier_check (max_severity==0) for info-only 0.0 drift notes.\n3. Durable Adaptation,\
    \ Guard Overhead, Amdahl Ceilings, and External Hardware Map:\n   - Measure CPU cost of block-level online adaptation\
    \ + E2E-020 checkpoint commit + SHIFT-JEV/Pause-and-Reflect/D2D-CP conformal guards.\n   - Compute Amdahl ceiling 1/(1-f)\
    \ separating frozen LLM forward share from downstream energy-head + guard share.\n   - Map external hardware/solver leads\
    \ (2512.12850 KANELÉ, 2604.03345 KAN HW Complexity, 2610.31339 CPC FPGA, 2604.17109 Parallel Inertia PIM, 2606.12478 Boltzmann\
    \ Attention, AndresCdo/kan-rust, VlaDexa/burn-efficient-kan, tchaumeny/RustIsing, peapods, srigas/jaxKAN, lockwo/isax,\
    \ avitai/artifex, Dicklesworthstone/frankenjax, Extropic Z1/TSU/THRML, Logical Intelligence Kona/Aleph) with explicit\
    \ zero local FPGA/TSU speedup claims.\nMODEL_SPECS: [unsloth/Qwen3.8-27B-GGUF Q4_K_M]. Requested inference_substrate_class:\
    \ model_load_no_generation. generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`)\
    \ at each phase boundary, before and after every call that can take minutes (model load, forward pass, benchmark, cargo\
    \ build, or subprocess), and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds.\
    \ Write any file over 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write\
    \ one huge file in one tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9792-* and\
    \ SCENARIO-REPORT-9792-*.\n3. Implement python/carnot/reporting/complete_cost_v827.py, complete_cost_worker_v827.py, scripts/experiments/experiment_9792_v827_complete_cost.py,\
    \ and tests/python/test_complete_cost_v827_9792.py in <=200-line chunks using local fixtures and AST import checks.\n\
    4. Run owned gating checks (pytest with 100.0 percent statement coverage, zero pre-existing importers, ruff check/format,\
    \ strict mypy, spec coverage).\n5. Run the 3-process live GPU1 cost benchmark (emitting progress per process and every\
    \ 20 queries; stop measurement by 3300s if needed) plus adaptation/guard overhead and Amdahl inventory.\n6. Run cold replay,\
    \ scripts/adversarial_verify.py (max_severity==0), scripts/verdict_row_consistency_lint.py --strict, and a 120s non-blocking\
    \ health_run. Publish atomically and reconcile ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9792), milestone\
    \ (2026.12.827), task_id (exp9792-complete-cost), run_date, duration_s, phase_timings_s, runner_identity, concurrent_model_count\
    \ (1), gpu_telemetry, task_classification (compute_bound), random_seed, reproducibility_checksum, MODEL_SPECS, inference_substrate\
    \ (live_gpu_qwen38_27b_pad512_complete_cost), inference_substrate_class (model_load_no_generation), requested_inference_substrate_class\
    \ (model_load_no_generation), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_complete_cost\
    \ or complete_null_v827_complete_cost.\n- verdict_class: positive | null | disqualified | blocked | partial.\n- service_cost_ready_score:\
    \ integer 0/1.\n- adaptation_cost_ready_score: integer 0/1.\n- cost_inventory_ready_score: integer 0/1.\n- max_cross_process_prob_diff,\
    \ exact_expected_match_rate, service_timing_summary, adaptation_guard_overhead, amdahl_ceiling_summary, external_hardware_operation_map,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9792_v827_complete_cost.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9793-rust-energy-head-parity
  prior_failures:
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
  title: 'Exp9793: Implement pure-Rust calibrated localized_contrastive_energy and KAN-TSL decision-head scorer in crates/carnot-core/src/bin/contrastive_energy_9793.rs,
    prove <=1e-12 float64 parity with Python across all 900 admitted HaluEval/general items (zero label access), and report
    Python-vs-Rust latency'
  phase: 3
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9793_v827_rust_energy_head_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9788-halueval-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9789-prospective-contrastive-energy
    artifact_field: static_predictions_ready_score
    op: ==
    value: 1
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nPRD FR-05, FR-08, and NFR-01/NFR-02 require dual-language Python/Rust\
    \ production parity with zero unsafe blocks in public APIs and exact numerical agreement between research Python heads\
    \ and production Rust scorers. Exp9788 admitted all 900 HaluEval/general feature vectors and Exp9789 exported exact float64\
    \ JSON weights for both localized_contrastive_energy (linear calibrated head) and kan_tsl_energy (1D-KAN spline + temperature-scaled\
    \ head) in fitted_heads_reference.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\
    \ conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/Cargo.toml\
    \ (serde, serde_json, sha2 already in dependencies!)\n- crates/carnot-core/src/direct_spline_8379.rs and crates/carnot-core/src/record_decision.rs\
    \ (READ-ONLY reference Rust patterns — do NOT modify!)\n- results/experiment_9788_v827_halueval_admission.json (static_feature_view_reference)\n\
    - results/experiment_9789_v827_prospective_contrastive_energy.json (fitted_heads_reference, prediction_seal_reference)\n\
    - openspec/capabilities/research-reporting/spec.md\n\nTASK:\n\nExp9793: Build a zero-unsafe standalone Rust scorer binary\
    \ at crates/carnot-core/src/bin/contrastive_energy_9793.rs that loads Exp9789's exported float64 JSON weights for localized_contrastive_energy\
    \ and kan_tsl_energy plus all 900 admitted HaluEval/general feature vectors from Exp9788 (zero label access!), scores\
    \ every item in Rust, proves exact numerical parity (max_abs_prob_diff <= 1e-12, decision_agreement_rate == 1.0) against\
    \ Python across all 900 items and against Exp9789's sealed TEST300 predictions, and reports measured Python-vs-Rust throughput\
    \ as a measurement only (zero wall-clock gate assertions). Deliver results/experiment_9793_v827_rust_energy_head_parity.json.\n\
    1. CRITICAL NON-MUTATION & SAFETY RULES:\n   - Do NOT modify any pre-existing Rust file (including crates/carnot-core/src/lib.rs\
    \ or Cargo.toml) or any pre-existing Python file in python/carnot/. Create ONLY new V827-owned files:\n     - crates/carnot-core/src/bin/contrastive_energy_9793.rs\
    \ (with #![forbid(unsafe_code)] and #[cfg(test)] mod tests)\n     - python/carnot/reporting/rust_energy_head_parity_9793.py\n\
    \     - scripts/experiments/experiment_9793_v827_rust_energy_head_parity.py\n     - tests/python/test_rust_energy_head_parity_9793.py\n\
    \   - NEVER open evaluator_labels.json (label_access_count == 0). Do NOT import Exp9788 or Exp9789 Python modules — read\
    \ their JSON/sidecar outputs by SHA256 only.\n2. Rust Scorer Implementation (crates/carnot-core/src/bin/contrastive_energy_9793.rs):\n\
    \   - Use #![forbid(unsafe_code)], pure std + serde + serde_json + sha2.\n   - Implement exact f64 feature standardization,\
    \ linear calibrated logit/sigmoid scoring for localized_contrastive_energy, 1D-KAN spline + temperature-scaled scoring\
    \ for kan_tsl_energy, and typed accept/reject/abstain decision thresholds matching Exp9789's exported schema.\n   - Include\
    \ comprehensive Rust unit tests (#[cfg(test)] mod tests) verified via cargo test -p carnot-core --bin contrastive_energy_9793,\
    \ cargo fmt --all -- --check (scoped to new file), and cargo clippy -p carnot-core --bin contrastive_energy_9793 -- -D\
    \ warnings.\n3. Cross-Language Parity & Benchmark (all 900 items, zero label access):\n   - Build release binary: cargo\
    \ build --release -p carnot-core --bin contrastive_energy_9793.\n   - Score all 900 items in both Python (pure float64\
    \ reference evaluator over Exp9789's exported JSON weights) and the compiled Rust release binary.\n   - Verify max_abs_prob_diff_linear\
    \ <= 1e-12, max_abs_prob_diff_kan_tsl <= 1e-12, decision_agreement_rate == 1.0 across all 900 items, AND verify TEST300\
    \ (300 items) match Exp9789's sealed prediction_seal_reference within 1e-12.\n   - Record all 900 per-item comparison\
    \ rows in rows/per_unit_rows (or compact sidecar if >5 MB while keeping full 300 TEST300 rows in primary JSON so primary\
    \ JSON stays < 10 MB).\n   - Measure repeated batch scoring latency in Python vs Rust release binary (100 batches x 900\
    \ items) and report python_batch_ms, rust_batch_ms, and observed_speedup_ratio strictly as reported measurements (never\
    \ pass/fail gates per current_milestone_only_v1).\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load.\
    \ generated_tokens=0.\n\nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary,\
    \ before and after every call that can take minutes (model load, forward pass, benchmark, cargo build, or subprocess),\
    \ and inside any long loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over\
    \ 200 lines in chunks of at most 200 lines with a progress message between tool calls. Never write one huge file in one\
    \ tool call.\n2. Update openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9793-* and SCENARIO-REPORT-9793-*.\n\
    3. Write crates/carnot-core/src/bin/contrastive_energy_9793.rs in <=200-line chunks with #![forbid(unsafe_code)] and thorough\
    \ Rust unit tests. Run rustfmt --check, cargo clippy -p carnot-core --bin contrastive_energy_9793 -- -D warnings, and\
    \ cargo test -p carnot-core --bin contrastive_energy_9793.\n4. Implement python/carnot/reporting/rust_energy_head_parity_9793.py,\
    \ scripts/experiments/experiment_9793_v827_rust_energy_head_parity.py, and tests/python/test_rust_energy_head_parity_9793.py\
    \ in <=200-line chunks using local fixtures and AST import checks.\n5. Run owned gating checks (pytest with 100.0 percent\
    \ Python statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage, Rust test/clippy/fmt).\n\
    6. Run the full 900-item Python-vs-Rust parity check and timing measurement, run cold replay, scripts/adversarial_verify.py\
    \ (max_severity==0), scripts/verdict_row_consistency_lint.py --strict, and a 120s non-blocking health_run. Publish atomically\
    \ and reconcile ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9793), milestone (2026.12.827), task_id\
    \ (exp9793-rust-energy-head-parity), run_date, duration_s, phase_timings_s, runner_identity, task_classification (synthesis_only),\
    \ random_seed (9793), reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_rust_python_parity_v827), inference_substrate_class\
    \ (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n- health_run:\
    \ object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_rust_energy_head_parity\
    \ or complete_null_v827_rust_energy_head_parity.\n- verdict_class: positive | null | disqualified | blocked | partial.\n\
    - rust_parity_ready_score: integer 0/1.\n- rust_unsafe_blocks_count (0), item_count (900), label_access_count (0), max_abs_prob_diff_linear,\
    \ max_abs_prob_diff_kan_tsl, sealed_test300_max_abs_diff, decision_agreement_rate, python_batch_ms, rust_batch_ms, observed_speedup_ratio,\
    \ cargo_test_passed (true), cargo_clippy_passed (true), rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9793_v827_rust_energy_head_parity.py --date {date}. Do NOT push.\
    \ Do NOT modify scripts/research_conductor.py."
- id: exp9794-halueval-dialogue-cohort-authority
  prior_failures:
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
  title: 'Exp9794: Seal 900 completely unexposed, single-response-per-dialogue HaluEval/dialogue items (<=512 Qwen3.8-27B
    tokens, zero ID/12-word-shingle overlap, TRAIN450/CAL150/TEST300, strictly unopened labels) for V828 cross-dataset generalization'
  phase: 4
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9794_v827_halueval_dialogue_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9785-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nOnce Exp9791 opens HaluEval/general TEST300, V828 needs a fresh,\
    \ completely unexposed second domain to test cross-dataset generalization and the 2606.29054 conformal risk certification\
    \ frontier under domain shift (HaluEval/general -> HaluEval/dialogue). Local disk already holds the immutable cached HaluEval/dialogue\
    \ parquet (/home/ianblenke/.cache/huggingface/hub/datasets--pminervini--HaluEval/snapshots/12a856119f03975a94509091e8cada3e6be6ead7/dialogue/data-00000-of-00001.parquet,\
    \ sha256:dcade191fe15536a0e833d642f3566fe1352b0cf8df3b984d62ad5f312725ced, 10,000 rows with columns knowledge, dialogue_history,\
    \ right_response, hallucinated_response). Filtering to <=512 Qwen3.8-27B tokens allows V828 to reuse retained Exp9774's\
    \ already-qualified L_pad=512 GPU1 runtime directly with zero runtime requalification!\n\nVALIDATION GATE POLICY (operator\
    \ decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a\
    \ reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on\
    \ checks of the code that this milestone creates or changes. Those checks include every existing test that imports a changed\
    \ module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer\
    \ shards, historical shards, repository-wide suites) are a repository health run. Run it after the gating checks, with\
    \ a time limit. The artifact field health_run is required: record what ran, and every failure and timeout. A health run\
    \ result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported measurement. It is never part of pass or fail, and new tests do not assert it. Exception: the external\
    \ Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum\
    \ duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a readiness score.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/halueval_general_cohort_9763.py and scripts/experiments/experiment_9763_v825_halueval_general_cohort_authority.py\
    \ (READ-ONLY proven cohort sealing & exposure-audit pattern!)\n- results/experiment_9763_v825_halueval_general_cohort_authority.json\
    \ (sha256:73010f146c68a226ad63a199a4f3bf627fde7ad975b9b58f827439e7f3bd93da)\n- openspec/capabilities/research-reporting/spec.md\n\
    \nTASK:\n\nExp9794: Build and seal a completely unexposed 900-item knowledge-grounded dialogue cohort from /home/ianblenke/.cache/huggingface/hub/datasets--pminervini--HaluEval/snapshots/12a856119f03975a94509091e8cada3e6be6ead7/dialogue/data-00000-of-00001.parquet\
    \ (sha256:dcade191fe15536a0e833d642f3566fe1352b0cf8df3b984d62ad5f312725ced) with strictly one selected response per dialogue\
    \ row (independent queries, deterministic seed=9794 balanced sampling, zero paired-row leakage), zero source_id overlap\
    \ and zero 12-word prose-body shingle overlap against all prior exposed corpus/manifest/authority files (including RAGTruth,\
    \ TruthfulQA, and Exp9763 HaluEval/general), exact Qwen3.8-27B embedded tokenizer length cap max_total_tokens <= 512,\
    \ pre-registered dual-pass protocol (conditional E(response|knowledge, dialogue_history) vs unconditional E(response_only))\
    \ plus cross-dataset transfer contrast from V827 HaluEval/general, and strictly unopened evaluator_labels.json sealed\
    \ before label inspection. Deliver results/experiment_9794_v827_halueval_dialogue_cohort_authority.json.\n1. CRITICAL\
    \ NON-MUTATION & LABEL-SEALING RULES:\n   - Do NOT modify any pre-existing file in python/carnot/. Create ONLY new V827-owned\
    \ files:\n     - python/carnot/reporting/halueval_dialogue_cohort_9794.py\n     - scripts/experiments/experiment_9794_v827_halueval_dialogue_cohort_authority.py\n\
    \     - tests/python/test_halueval_dialogue_cohort_9794.py\n   - Seal TRAIN450/CAL150/TEST300 role assignments strictly\
    \ from text/length/ID metadata BEFORE consulting right_response vs hallucinated_response labels, and write labels ONLY\
    \ to separate evaluator_labels.json (never into public_roster.json or shard_a/b/c.json).\n2. Independent Single-Response\
    \ Sampling & Length Cap (<=512 tokens):\n   - Authenticate /home/ianblenke/.cache/huggingface/hub/datasets--pminervini--HaluEval/snapshots/12a856119f03975a94509091e8cada3e6be6ead7/dialogue/data-00000-of-00001.parquet\
    \ by exact SHA256 (sha256:dcade191fe15536a0e833d642f3566fe1352b0cf8df3b984d62ad5f312725ced).\n   - Using the pinned Qwen3.8-27B\
    \ GGUF embedded tokenizer (CPU-only metadata read, no GPU model load!), construct literal conditional (\"Knowledge: ...\\\
    nDialogue:\\n...\\nAssistant: <response>\\n\") and unconditional (\"Assistant: <response>\\n\") prompts.\n   - For each\
    \ candidate dialogue row, deterministically assign candidate polarity via SHA256(seed=9794, row_id) so each row contributes\
    \ at most ONE response (zero paired-response leakage) while verifying both conditional and unconditional token lengths\
    \ <= 512 and answer_token_count >= 4.\n3. Comprehensive Exposure Audit:\n   - Scan all prior structured data/ files, canonical\
    \ results/ cohort/authority primaries, and results/raw rosters (including Exp9763 HaluEval/general) to enforce source_id_overlap_count\
    \ == 0 and prose_shingle_overlap_count == 0 (12-word normalized prose-body shingles).\n   - Select exactly 900 clean unexposed\
    \ items, assign TRAIN450/CAL150/TEST300 strictly prior to label access (roles_sealed_before_label_access=true), split\
    \ into three balanced 300-item shards (shard_a.json, shard_b.json, shard_c.json), and publish seal.json + public_roster.json\
    \ + evaluator_labels.json under results/raw/experiment_9794_v827_halueval_dialogue_cohort_authority/.\n4. Pre-Registered\
    \ Protocol: pin exact localized_contrastive_energy (16 features), fair probability_length_rich (14 features), 10,000-draw\
    \ paired bootstrap (seed=9794, tail=0.025), and 2606.29054 cross-dataset transfer diagnostic from V827 HaluEval/general\
    \ to V828 HaluEval/dialogue.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\
    \nCONCRETE STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after\
    \ every call that can take minutes (model load, forward pass, benchmark, cargo build, or subprocess), and inside any long\
    \ loop with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks\
    \ of at most 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update\
    \ openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9794-* and SCENARIO-REPORT-9794-*.\n3. Implement python/carnot/reporting/halueval_dialogue_cohort_9794.py,\
    \ scripts/experiments/experiment_9794_v827_halueval_dialogue_cohort_authority.py, and tests/python/test_halueval_dialogue_cohort_9794.py\
    \ in <=200-line chunks using local fixtures and AST import checks.\n4. Run owned gating checks (pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage).\n5. Run the exposure\
    \ audit, tokenizer length filtering, and cohort sealing script, emitting progress per phase.\n6. Run cold replay, scripts/adversarial_verify.py\
    \ (max_severity==0), scripts/verdict_row_consistency_lint.py --strict, and a 120s non-blocking health_run. Publish atomically\
    \ and reconcile ops/spec docs.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9794), milestone (2026.12.827), task_id\
    \ (exp9794-halueval-dialogue-cohort-authority), run_date, duration_s, phase_timings_s, runner_identity, task_classification\
    \ (synthesis_only), random_seed (9794), reproducibility_checksum, MODEL_SPECS ([]), inference_substrate (cpu_halueval_dialogue_cohort_authority_v827),\
    \ inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle (false).\n- gate_policy: current_milestone_only_v1.\n\
    - health_run: object with ran, passed, failed, timeouts, wall_time_s, affects_gate=false.\n- honest_verdict: complete_positive_v827_halueval_dialogue_cohort_authority\
    \ or complete_null_v827_halueval_dialogue_cohort_authority.\n- verdict_class: positive | null | disqualified | blocked\
    \ | partial.\n- dialogue_cohort_authority_ready_score: integer 0/1.\n- item_count (900), source_id_overlap_count (0),\
    \ prose_shingle_overlap_count (0), max_total_tokens, roles_sealed_before_label_access (true), public_roster_reference,\
    \ shard_a_reference, shard_b_reference, shard_c_reference, seal_reference, evaluator_labels_reference, preregistered_protocol,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9794_v827_halueval_dialogue_cohort_authority.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9795-capstone
  title: 'Exp9795: Unconditionally reconcile all 11 V827 outcomes (Exp9785-Exp9795), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V826 lineage read-only, and freeze honest continuation boundaries for V828 under current_milestone_only_v1'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.827
  deliverable: results/experiment_9795_v827_capstone.json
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
  prompt: "CONTEXT:\n\nWork in {project_root} on {date}.\n\nReconcile all 11 V827 tasks (Exp9785-Exp9795) unconditionally\
    \ under gate_policy = current_milestone_only_v1, preserve V789-V826 lineage without modifying historical_contract_inputs.py,\
    \ recompute stable G1-G4 via scripts/publication_gate.py --json, and emit honest continuation boundaries for V828.\n\n\
    VALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks include every\
    \ existing test that imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n\
    2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run.\
    \ Run it after the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every\
    \ failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert\
    \ it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v826_capstone_9784.py and openspec/change-proposals/v826-capstone-inputs.json\
    \ (READ-ONLY proven V826 capstone pattern with preserved-path rollover support!)\n- results/experiment_9784_v826_capstone.json\
    \ (sha256:051c60efa28f16f940b79b125daeda180784a5a2910b1ea8066ee89189aa24d7)\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (READ-ONLY — DO NOT MODIFY!)\n- scripts/publication_gate.py\n- openspec/capabilities/research-reporting/spec.md\n\n\
    TASK:\n\nExp9795: Unconditionally reconcile all 11 V827 tasks (Exp9785-Exp9795) under gate_policy = current_milestone_only_v1,\
    \ authenticate V826 preserved design/queue and Exp9784 alongside V789-V826 lineage in openspec/change-proposals/v827-capstone-inputs.json,\
    \ run scripts/publication_gate.py --json, enforce <10 MB primary JSON via hashed sidecars, and freeze honest continuation\
    \ decisions for V828. Deliver results/experiment_9795_v827_capstone.json.\n1. CRITICAL NON-MUTATION RULE: Do NOT modify\
    \ python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared Python module. Create ONLY new V827-owned\
    \ files:\n   - python/carnot/reporting/v827_capstone_9795.py\n   - scripts/experiments/experiment_9795_v827_capstone.py\n\
    \   - tests/python/test_v827_capstone_9795.py\n   - openspec/change-proposals/v827-capstone-inputs.json\n   Use AST import\
    \ inspection (zero pre-existing importers) and local test fixtures.\n2. Inspect and authenticate every V827 task outcome\
    \ (Exp9785-Exp9794) by SHA256 if present, or record disposition=\"missing\"/\"blocked\" honestly if absent or gate-blocked.\
    \ Never infer scientific success from missing, blocked, or null artifacts.\n3. Preserve V789-V826 lineage data-driven\
    \ in v827-capstone-inputs.json (authenticating V826 preserved design sha256:6aba9d51f31fc7cfbb83b4f7f84eb75bac0b370a3ff96385088d9c92c11c5a7e,\
    \ V826 preserved queue sha256:3f26ab67f94fe5a50730b07cf65c8ff21a764f143d64ee1ae7892dda4f23e5e3, and Exp9784 sha256:051c60efa28f16f940b79b125daeda180784a5a2910b1ea8066ee89189aa24d7)\
    \ and support preserved-path rollover authentication + private-output scratch isolation (REQ-REPORT-9734-PRIVATE-OUTPUT)\
    \ so future V828 rollover keeps V827 tests green.\n4. Run scripts/publication_gate.py --json and report exact G1-G4 gates\
    \ and unmet_gates (never deprecated publication_blocker_count). Report current_science_paper_ready=true ONLY if G1-G4\
    \ all pass AND Exp9791 independent_generalization_score==1 AND Exp9792 service_cost_ready_score==1.\n5. Record monotonic\
    \ phase_timings_s, runner_identity, task_classification=synthesis_only, all 11 outcome_rows (rows/per_unit_rows), and\
    \ honest continuation_decisions for halueval_contrastive_energy, shifted_learning, complete_cost, rust_parity, halueval_dialogue_cohort,\
    \ and victris_v28.\nMODEL_SPECS: []. Requested inference_substrate_class: no_model_load. generated_tokens=0.\n\nCONCRETE\
    \ STEPS:\n\n1. Emit a flushed progress line (`print(..., flush=True)`) at each phase boundary, before and after every\
    \ call that can take minutes (model load, forward pass, benchmark, cargo build, or subprocess), and inside any long loop\
    \ with a 60-second heartbeat so every silence gap stays below 600 seconds. Write any file over 200 lines in chunks of\
    \ at most 200 lines with a progress message between tool calls. Never write one huge file in one tool call.\n2. Update\
    \ openspec/capabilities/research-reporting/spec.md with REQ-REPORT-9795-* and SCENARIO-REPORT-9795-*.\n3. Implement python/carnot/reporting/v827_capstone_9795.py,\
    \ scripts/experiments/experiment_9795_v827_capstone.py, tests/python/test_v827_capstone_9795.py, and openspec/change-proposals/v827-capstone-inputs.json\
    \ in <=200-line chunks using local fixtures and AST import checks.\n4. Run owned gating checks (pytest with 100.0 percent\
    \ statement coverage, zero pre-existing importers, ruff check/format, strict mypy, spec coverage, cold replay).\n5. Run\
    \ the 600s time-limited non-blocking health_run over historical/consumer suites and record exact ran/passed/failed/timeouts\
    \ lists and elapsed seconds in health_run.\n6. Offload bulky tables to hashed sidecars so results/experiment_9795_v827_capstone.json\
    \ stays < 10,485,760 bytes. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict, publish\
    \ atomically, and reconcile openspec/, _bmad/traceability.md, ops/status.md, and ops/changelog.md.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9795), milestone (2026.12.827), task_id (exp9795-capstone), run_date, duration_s, phase_timings_s,\
    \ runner_identity, task_classification (synthesis_only), random_seed, reproducibility_checksum, MODEL_SPECS ([]), inference_substrate\
    \ (cpu_v827_capstone_reconciliation), inference_substrate_class (no_model_load), generated_tokens (0), verifier_is_oracle\
    \ (false).\n- gate_policy: current_milestone_only_v1.\n- health_run: object with ran, passed, failed, timeouts, wall_time_s,\
    \ affects_gate=false.\n- honest_verdict: complete_positive_v827_reconciliation or complete_disqualified_v827_reconciliation.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- reconciliation_ready_score: integer 0/1.\n- publication_gates\
    \ (G1-G4 from publication_gate.py --json), current_science_paper_ready, historical_lineage_count, preserved_v826_reference,\
    \ outcome_rows (11 rows), continuation_decisions, halueval_science_summary, shifted_learning_summary, cost_summary, rust_parity_summary,\
    \ dialogue_cohort_summary, victris_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9795_v827_capstone.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
