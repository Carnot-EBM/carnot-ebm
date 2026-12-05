# Carnot Research Roadmap v831: V830 Retained All-3 FEVER Gold Evidence Shards & L_pad=512 Runtime, Clean 900-Item FEVER Admission & Sealed TEST300 Pure-CAL150 Fixed-Sequence Clopper-Pearson/SAFER/SCoRE/SCRC Energy & Grounded Transfer Audit, Shifted Self-Learning (qa->fever), FEVER Native Service Cost & Pure-Rust Parity, PRMBench Step-Level Reasoning Authority & 3-Shard Logits, and Victris v32

**Milestone:** 2026.12.831
**Created:** 2026-12-05 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.830, complete (`experiments_completed=13` in `results/operational_retro_2026_12_830.json`, `sha256:c32dd09fe757d256e3b27ec6e44cdbe624120b2b5705c740becc9e7109fbe738`, `169.9 min` total, all 13 tasks passed cleanly with zero adversarial flags). `Exp9822` contract, `Exp9823` QA admission, `Exp9824` Victris `v31_exp9824` (`max_tick_ms=1.6508`), `Exp9825` QA static/transfer heads (`fitted_heads` `sha256:acabf2de...`), `Exp9826` QA shifted self-learning, `Exp9827` QA `TEST300` audit (in-domain heads saturated at `0.9912`–`0.9960` AUROC; grounded `dialogue -> qa` transfer reached `0.9563` AUROC beating open-domain `general -> qa` `0.1737` by **`+77.08pp`** `CI95 [+0.7110, +0.8276]`; `SAFER` Clopper-Pearson and `SCoRE` broke Hoeffding `SCRC`'s `alpha=0.2` dead-zone certifying `149/300` at `1.34%` error and `146/300` at `0.68%` error; full-vector `adaptive_kan_tsl_refit` cured V829's 1D stall by `+4.29pp` AUROC / `+0.0640` Brier), `Exp9828` QA native service cost (`0.0` drift, `100%` parity, Amdahl LLM ceiling `13.13x`), `Exp9829` TAUTOLOGY-clean pure-Rust QA parity (`0` unsafe, `max_abs_prob_diff_all_heads=0.0`, resolving V829 `Exp9816`), `Exp9830` fast-bounded `FEVER Gold Evidence` cohort (`900` claims, `<=305` tokens, `0.77s` scan, unopened labels), `Exp9831`–`Exp9833` all three FEVER GPU1 shards (`0.0` spot-check error, 1,800 forwards, 90 raw `.npy` pairs), and `Exp9834` capstone (`milestone=2026.12.830`, G1–G4 all `true`) all passed cleanly.
**Execution contract:** Exactly **13 tasks, Exp9835 through Exp9847**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V830 preserved queue](research-roadmap-v830-queue-preserved-20261205.yaml) (`sha256:33d61235af3a8cfed9b1d58abc5b77286c56358d7e1dd1f64b859f4c2d460314`) and [V830 preserved design](research-roadmap-v830-preserved-20261205.md) (`sha256:5da12b129e94961fb27b70f55ba56d3e72c9608f8a12dcd79c836ed010b7bc3e`) are saved byte for byte alongside `openspec/change-proposals/v830-contract-inputs.json` (`sha256:b71a38cbd0a11c152bcc7da009c1023d70c6ac10392dc9680c1821b7b9f8479c`), `openspec/change-proposals/v830-capstone-inputs.json` (`sha256:573f5975217943f838b7722f076883e5823577ee4b5baaac6ea3484a9e44f969`), `results/operational_retro_2026_12_830.json` (`sha256:c32dd09fe757d256e3b27ec6e44cdbe624120b2b5705c740becc9e7109fbe738`), and all 13 V830 artifacts (`Exp9822`–`Exp9834`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V830 proved and why V831 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V830 Contract (`Exp9822`) & Capstone (`Exp9834`) | **BOTH PASSED (`contract_ready_score=1`, `reconciliation_ready_score=1`, zero flags):** read-only `historical_contract_inputs.py`, AST importer checks, seven-asset retention, and exact `milestone=2026.12.830` assertion. | Does not qualify V831's 13-task contract or retain `Exp9830`–`Exp9833` FEVER assets and `Exp9825` QA transfer heads directly. |
| `HaluEval/qa` Static, Transfer & Certification (`Exp9823`, `Exp9825`, `Exp9827`) | **CEILING SATURATION + GROUNDED TRANSFER WIN + `SAFER`/`SCoRE` BREAKTHROUGH (`qa_audit_complete_score=1`):** in-domain heads reached `0.9912`–`0.9960` AUROC (`kan_tsl_energy` `0.9960`); grounded `dialogue -> qa` (`0.9563`/`0.9445`) beat open-domain `general -> qa` (`0.1737`) by **`+77.08pp`** (`CI95 [+0.7110, +0.8276]`); `SAFER` Clopper-Pearson (`149/300` at `1.34%` error) and `SCoRE` (`146/300` at `0.68%` error) broke Hoeffding `SCRC`'s `0/300` dead-zone at `alpha=0.2`. | Two exact certification gaps remain: (1) Bonferroni-101 pushed `0/69` `CAL150` errors from `0.0425` to `0.1044 > 0.10`, blocking `alpha=0.1`; and (2) reusing `CAL150` for temperature choice prevented an independent target certificate. V831 `Exp9838`/`Exp9840` solve both on `FEVER Gold Evidence` with a **Zero-Leakage Pure-`CAL150` (5-fold OOF `TRAIN450` temperature) + Fixed-Sequence Clopper-Pearson (`FST-CP`, `PriceCheck` `2609.37493`)** lane. |
| `HaluEval/qa` Shifted Self-Learning (`Exp9826` -> `Exp9827`) | **PRIOR RECOVERY + 1D STALL CURED (`qa_online_predictions_ready_score=1`, honest ceiling null vs control):** `adaptive_localized_energy` (`0.9896`) beat `frozen_dialogue_prior` by `+4.51pp` AUROC (`+0.2466` Brier); full-vector `adaptive_kan_tsl_refit` (`0.9874`) beat legacy 1D (`0.9445`) by `+4.29pp` AUROC (`+0.0640` Brier). | Contrast vs `adaptive_probability_length_rich` (`0.9861`) stayed honest null (`+0.35pp`) at `0.99` ceiling. V831 `Exp9839` tests genuine cross-corpus shift (`HaluEval/qa -> FEVER Gold Evidence`) with `LACI`/`COP`/`Retrospective-OCP`/`PriceCheck` shadows. |
| QA Native Service Cost (`Exp9828`) & Pure-Rust Parity (`Exp9829`) | **BOTH PASSED CLEANLY (`service_cost_ready_score=1`, `qa_rust_parity_ready_score=1`, zero flags):** `0.0` 3-process drift, `100%` native parity, Amdahl LLM ceiling `13.13x`, `0` unsafe Rust blocks, `max_abs_prob_diff_all_heads=0.0`, closing V829 `Exp9816`'s TAUTOLOGY quarantine. | Covers `HaluEval/qa` only. V831 `Exp9841`–`Exp9842` extend complete-service cost, GPU telemetry, and zero-unsafe pure-Rust parity (including `Pure-CAL150 FST-CP`) to `FEVER Gold Evidence`. |
| `FEVER Gold Evidence` Cohort + 3 Shards (`Exp9830`–`Exp9833`) | **ALL FOUR PASSED (`fever_cohort_authority_ready_score=1`, `fever_logits_a/b/c_ready_score=1`):** 900 unexposed Wikipedia claims (`<=305` tokens, `0.77s` exposure scan), 1,800 live GPU1 forwards, 90 raw `.npy` pairs, `0.0` spot-check error, `0` label access. | Retained directly by V831 `Exp9835` (`~115 min` saved). Phase 4 (`Exp9843`–`Exp9846`) expands further beyond fact/QA to **step-level mathematical & logical reasoning verification (`hitsmy/PRMBench_Preview`)**. |
| Victris `v31_exp9824` (`Exp9824`) | **PASSED (`victris_v31_ready_score=1`, `verdict_class=null` offline, `max_tick_ms=1.6508 <= 1000ms`):** qualified `SAFER`, `2604.23987`, and `2609.04445` across 31 generations. | Offline only (`arena-sim` absent); does not yet include `LACI` (`2611.36016`), `COP` (`2512.07770`), or `Retrospective-OCP` (`2511.04275`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`) + Zero-Leakage Finite-Sample Selective Certification Beyond HaluEval (`FEVER Gold Evidence`):** All eight passed upstream assets (`Exp9774` runtime, `Exp9830` FEVER cohort, `Exp9831`–`Exp9833` all 3 FEVER shards, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads) are retained directly inside `Exp9835`. `Exp9836` admits all 900 FEVER items with 90-pair float64 cold recompute (`diff<=1e-12`). `Exp9838` preserves `Exp9830`'s exact pre-registered protocol (12 arms including 3-source transfer `qa/dialogue/general -> fever`) AND adds a **Zero-Leakage Pure-`CAL150` lane** (5-fold out-of-fold temperature selection strictly inside `TRAIN450`) paired with **Fixed-Sequence Clopper-Pearson (`FST-CP`, `PriceCheck` `arXiv:2609.37493`)** alongside `SAFER`, `SCoRE`, and `SCRC`, closing both V830's `CAL150` temperature-reuse leak and its `alpha=0.1` Bonferroni-101 cliff before `Exp9840` opens FEVER `TEST300` once (`N=300`, 10,000 draws, `seed=9830`).
2. **FR-06 / FR-11: Cross-Corpus Continuous Self-Learning (`HaluEval/qa -> FEVER Gold Evidence`) and Victris `v32_exp9837`:** `Exp9837` advances Victris to `v32_exp9837` with **Locally Adaptive Conformal Inference (`LACI`, `2611.36016`)**, **Conformal Optimistic Prediction (`COP`, `2512.07770`, ICLR 2026)**, **Retrospective-Adjustment OCP (`2511.04275`)**, and 32-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9839` runs causal delayed-block continuous self-learning (`V830 HaluEval/qa prior -> FEVER STREAM450`, 15 blocks of 30) with full-vector `adaptive_kan_tsl_refit`, real E2E-020 exit-73 recovery (`0.0` diff), and non-interfering `LACI`/`COP`/`Retrospective-OCP`/`PriceCheck` + V830–V825 shadows.
3. **FR-05 / FR-08 / NFR-01 & Step-Level Mathematical/Logical Process Reasoning (`hitsmy/PRMBench_Preview`):** `Exp9841` measures native `flash_attn=True` FEVER complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, full `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`), V831 guard overhead, Amdahl ceilings, and 2026 external hardware/solver leads. `Exp9842` proves TAUTOLOGY-clean zero-unsafe pure-Rust FEVER parity (`crates/carnot-core/src/bin/contrastive_energy_9842.rs`, `<=1e-12` across all 900 FEVER items including Pure-`CAL150` `FST-CP`, `SAFER`, `SCoRE`, `SCRC`, and 3-source transfer). Phase 4 (`Exp9843`–`Exp9846`) expands beyond QA and Wikipedia claims to **multi-step mathematical & logical reasoning verification (`hitsmy/PRMBench_Preview`, 600 unique-question items = `TRAIN300/CAL100/TEST200`, both arms verified `<=512` tokens across 8 reasoning error categories, zero exposure)** and collects all three deterministic GPU1 shards (`0:200`, `200:400`, `400:600`, 400 forwards & 20 raw `.npy` pairs per shard) for zero-GPU auditing in V832.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V831. Generator weights stay frozen.

## Research recorded before experiment design

The V831 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-05 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *PriceCheck: Risk-Controlled Selective LLM Answering by Pricing Label-Free Checks* ([`arXiv:2609.37493`](https://arxiv.org/abs/2609.37493)) | Motivates **Fixed-Sequence Clopper-Pearson (`FST-CP`)** on Zero-Leakage Pure-`CAL150` in `Exp9838`/`Exp9840`/`Exp9842`, shadow in `Exp9839`, overhead in `Exp9841`, preregistered in `Exp9843` | Strictly `CAL150`-sealed after 5-fold OOF `TRAIN450` temperature selection; never touches `TEST300` |
| *Locally Adaptive Conformal Inference (`LACI`)* ([`arXiv:2611.36016`](https://arxiv.org/abs/2611.36016)), *Conformal Optimistic Prediction (`COP`)* ([`arXiv:2512.07770`](https://arxiv.org/abs/2512.07770), ICLR 2026), & *Retrospective-Adjustment OCP* ([`arXiv:2511.04275`](https://arxiv.org/abs/2511.04275)) | Active controllers in `Exp9837` (`v32_exp9837`), non-interfering online shadows in `Exp9839`–`Exp9840`, overhead slice in `Exp9841` | External 1000 ms reply gate only in `Exp9837`; never alters sealed `Exp9830` primary gates |
| *Tail-CRC: Single-Rollout Conformal Risk Control for Hard-Budget LLM Reasoning* (Nov 2026), HF *ReARTeR* / *GPRM* / *R2S*, OpenReview *PACE* / *RLSR* / *SelectLLM* / *Conformal Risk-Controlled Routing* | Motivates Phase 4 expansion to `hitsmy/PRMBench_Preview` (`Exp9843`–`Exp9846`) and logged as deferred leads in `Exp9840`–`Exp9841` | Reference only; frozen generator weights unchanged |
| *Division-Free FPGA KAN Online Learning* ([`arXiv:2603.04133`](https://arxiv.org/abs/2603.04133), [`arXiv:2512.18921`](https://arxiv.org/abs/2512.18921)), *Multilevel Spline-Knot KAN* ([`arXiv:2603.04827`](https://arxiv.org/abs/2603.04827)), *1M p-bit 18-FPGA* (`2606.25313`), *KANELÉ* (`2512.12850`), Extropic `Z1`/`THRML`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, `srigas/jaxkan`, `VlaDexa/burn-efficient-kan`, `tchaumeny/RustIsing` | External hardware and solver operation-mapping leads in `Exp9841` and pure-Rust parity context in `Exp9842` | External leads only; zero local FPGA, RISC-V, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained V826-V830 assets: Exp9774 L_pad=512 GPU1 runtime, Exp9830 FEVER cohort, Exp9831-Exp9833 FEVER Shards A/B/C, Exp9825 QA heads, Exp9812 dialogue heads, Exp9799 general heads"]
  P["Validation Gate Policy (current_milestone_only_v1) + Pure-CAL150 FST-CP + Read-Only historical_contract_inputs.py + TAUTOLOGY-Clean Rust Schema + Fast Exposure Scan"]
  C["Exp9835: V831 13-task contract, V780-V830 isolation, retain 8 upstream assets"]
  M["Exp9836: Clean 900-item FEVER Gold Evidence admission + 90-pair cold recompute (diff<=1e-12) + zero label access"]
  V["Exp9837: Victris v32 LACI (2611.36016), COP (2512.07770), Retrospective-OCP (2511.04275), 32-Gen Conformal Elo"]
  S["Exp9838: FEVER prospective static & 3-source transfer heads (12 arms) + Zero-Leakage Pure-CAL150 FST-CP / SAFER / SCoRE / SCRC"]
  L["Exp9839: Cross-corpus shifted FR-11 self-learning (V830 QA prior -> FEVER STREAM450, adaptive_kan_tsl_refit) + E2E-020 exit-73 + V831-V825 shadows"]
  E["Exp9840: One-shot sealed FEVER TEST300 audit (N=300, 10k bootstrap, seed=9830, GAP-ORACLE-DISTINCT + Pure-CAL150 FST-CP alpha=0.1 + transfer + self-learning)"]
  K["Exp9841: Native flash_attn=True L_pad=512 FEVER complete-service cost (3 GPU1 procs, 0.0 drift, 100% parity, GPU telemetry) + external HW/solver map"]
  R["Exp9842: TAUTOLOGY-clean zero-unsafe pure-Rust FEVER linear + KAN-TSL + 3-source transfer + Pure-CAL150 FST-CP/SAFER/SCoRE/SCRC scorer (<=1e-12 parity on 900 items)"]
  Q["Exp9843: Fast-bounded PRMBench_Preview cohort authority (600 unique-question reasoning steps, <=512 tokens both arms, 8 error categories, zero overlap)"]
  QA["Exp9844: PRMBench Shard A (0:200, 400 GPU1 forwards, 20 raw pairs, profiled telemetry)"]
  QB["Exp9845: PRMBench Shard B (200:400, 400 GPU1 forwards, 20 raw pairs, profiled telemetry)"]
  QC["Exp9846: PRMBench Shard C (400:600, 400 GPU1 forwards, 20 raw pairs, profiled telemetry)"]
  Z["Exp9847: Unconditional 13-outcome V831 capstone reconciliation (assert milestone==2026.12.831) preserving V789-V830 lineage"]
  P --> C
  O --> C
  C --> M
  M --> S --> E
  M --> L --> E
  C -. "static & QA/dialogue/general-head authorities" .-> S
  C -. "online & QA-head authorities" .-> L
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

Labels stay strictly outside model inputs. `Exp9830` sealed `FEVER Gold Evidence` `TRAIN450/CAL150/TEST300` roles before label derivation, and `TEST300` labels remain unopened until `Exp9840` authenticates `Exp9838` and `Exp9839` seals. `Exp9843` seals `PRMBench_Preview` roles before label derivation, and `Exp9844`–`Exp9846` keep PRMBench labels strictly unopened (`label_access_count=0`). All four GPU tasks (`Exp9841`, `Exp9844`–`Exp9846`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V831 Contract (Retaining All 8 Upstream Assets), Clean 900-Item FEVER Admission, and Victris v32 (Exp9835–Exp9837)

`Exp9835` qualifies the 13-task V831 (`2026.12.831`) contract, isolates V780–V830 data-driven in `v831-contract-inputs.json` without modifying `historical_contract_inputs.py`, and directly retains `Exp9774` runtime, `Exp9830` FEVER cohort, all three passed FEVER shards (`Exp9831`–`Exp9833`), `Exp9825` frozen QA heads, `Exp9812` frozen dialogue heads, and `Exp9799` frozen general heads, saving ~115 minutes of duplicate work.

`Exp9836` admits all 900 unexposed `FEVER Gold Evidence` dual-pass items, cold-recomputes all 90 archived raw `.npy` pairs in float64 (`max_abs_recompute_diff <= 1e-12`), enforces `label_access_count=0`, and publishes hashed static and online feature views with explicit `target_model="not_applicable_no_model_load"`.

`Exp9837` advances FR-11 continuous self-learning in Victris from `v31_exp9824` to `v32_exp9837` without modifying older Victris modules, integrating `LACI` (`2611.36016`), `COP` (`2512.07770`, ICLR 2026), `Retrospective-OCP` (`2511.04275`), and 32-generation Conformal Elo under the external 1000 ms reply budget gate only.

## Phase 2 — FEVER Prospective Static & 3-Source Transfer Heads (Pure-`CAL150` `FST-CP` + `SAFER`/`SCoRE`/`SCRC`), Cross-Corpus Shifted Self-Learning, and Sealed FEVER `TEST300` Audit (Exp9838–Exp9840)

`Exp9838` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `FEVER Gold Evidence` `TRAIN450/CAL150`, sealing 8 FEVER-trained arms and 4 zero-shot transfer arms (`qa -> fever` localized/combined, `dialogue -> fever` localized, `general -> fever` localized), preserving `Exp9830`'s exact pre-registered Lane A (`CAL150` temp + `SAFER`/`SCoRE`/`SCRC`/`FST-CP`) AND adding Lane B (**Zero-Leakage Pure-`CAL150`**: 5-fold OOF `TRAIN450` temperature selection + `FST-CP` `PriceCheck` `2609.37493` on untouched `CAL150`).

`Exp9839` tests cross-corpus FR-11 shifted continuous self-learning outside HaluEval (`V830 HaluEval/qa prior -> FEVER STREAM450`, 15 delayed blocks of 30) with local helper isolation, full-vector `adaptive_kan_tsl_refit`, real fresh-subprocess E2E-020 exit-73 crash recovery (`0.0` resume diff), and non-interfering V831 (`LACI`/`COP`/`Retrospective-OCP`/`PriceCheck`) + V830–V825 shadows.

`Exp9840` authenticates `Exp9838` and `Exp9839` prediction seals before opening `Exp9830`'s `FEVER Gold Evidence` `TEST300` labels once (`N=300`, 10,000 paired bootstrap draws, `seed=9830`, `tail=0.025`), auditing `GAP-ORACLE-DISTINCT`, Zero-Leakage Pure-`CAL150` `FST-CP` (`alpha=0.1` breakthrough test), `SAFER` vs `SCoRE` vs Hoeffding `SCRC`, 3-source cross-dataset transfer, shifted self-learning, `2606.29054` CRC phase diagram, length-tertile slices, and all 300 per-unit rows.

## Phase 3 — Native `flash_attn=True` FEVER Complete-Service Cost and TAUTOLOGY-Clean Pure-Rust FEVER Parity (Exp9841–Exp9842)

`Exp9841` benchmarks 3 fresh GPU1 processes on the first 100 sealed `FEVER Gold Evidence` `TEST300` items (600 live forwards, `0.0` drift, `100%` native parity, full `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, profiled `phase_timings_s`), measures V831 guard and adaptation overhead, computes Amdahl ceilings, and maps updated 2026 external hardware/solver leads.

`Exp9842` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9842.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all 900 admitted FEVER items across linear, KAN-TSL, 3-source transfer, and both Lane A (`SAFER`/`SCoRE`/`SCRC`/`FST-CP`) and Lane B (`Pure-CAL150 FST-CP`) thresholds (`<=1e-12` float64 parity, `100%` decision agreement, zero label access), emitting one top-level `max_abs_prob_diff_all_heads` and a structured nested `parity_breakdown`.

## Phase 4 — Fast-Bounded `PRMBench_Preview` Step-Level Reasoning Cohort Authority, Complete 3-Shard `L_pad=512` PRMBench Logit Collection, and Unconditional V831 Capstone (Exp9843–Exp9847)

`Exp9843` expands beyond HaluEval and Wikipedia claims to cached `hitsmy/PRMBench_Preview` (`696` both-arms-valid `<=512`-token unique-question math/logic steps across 8 reasoning error categories), sealing 600 completely unexposed unique-question items (`300` correct + `300` error, `TRAIN300/CAL100/TEST200` sealed before label derivation, explicit tokenizer-metadata `target_model`, Pure-`CAL100` `FST-CP`/`SAFER`/`SCoRE` preregistered) using `Exp9830`'s fast bounded corpus-only exposure scan.

`Exp9844`, `Exp9845`, and `Exp9846` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three `PRMBench_Preview` shards (`0:200`, `200:400`, `400:600`; 400 live GPU1 forwards and 20 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, profiled phase timings and GPU telemetry), preparing Carnot's first multi-step mathematical/logical reasoning verification corpus for zero-GPU auditing in V832.

`Exp9847` unconditionally reconciles all 13 V831 outcomes (`Exp9835`–`Exp9847`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V830 lineage read-only with rollover-safe authentication, explicitly asserts `milestone == "2026.12.831"`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V832.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 12-arm fitting + 5-fold OOF Pure-`CAL150` `FST-CP`/`SAFER`/`SCoRE`/`SCRC` sweep, 10,000-draw bootstrap, real E2E-020 exit-73 recovery, Rust `cargo build --release`/`test`/`clippy`, and bounded `PRMBench_Preview` cohort sealing. |
| Private disk | At least 10 GiB free for 60 fresh `PRMBench_Preview` raw dual-pass `.npy` logit pairs, hashed sidecars, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9841` FEVER service cost and `Exp9844`–`Exp9846` PRMBench Shards A/B/C) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`), logging `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection="single_gpu_leased_gpu1"`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9841`, `Exp9844`–`Exp9846`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9837` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2603.04133` / `2512.18921` division-free FPGA KAN, `2603.04827` Multilevel KAN, `2606.25313` 1M p-bit 18-FPGA, `2512.12850` KANELÉ, `2609.26067` FuncCode, `2602.23455` BiKA, `2608.00737` Embedded RISC-V KAN, Extropic `Z1`/`THRML`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (<=60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, emits explicit `target_model` provenance, monotonic `phase_timings_s`, and `runner_identity` (plus `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection` on GPU tasks), checks `adversarial_verify.py --json` via `verifier_check` (`max_severity==0`), and records required field `health_run`.

`Exp9835` uses Claude Opus (`max_turns=100`) for read-only contract isolation and eight-asset retention. Formulaic 900-item FEVER admission, TAUTOLOGY-clean pure-Rust scorer parity, `PRMBench_Preview` cohort sealing, and PRMBench Shards A/B/C (`Exp9836`, `Exp9842`, `Exp9843`, `Exp9844`, `Exp9845`, `Exp9846`) use Codex `gpt-6.1-sol`. Victris v32, FEVER prospective static/transfer energy, shifted self-learning, sealed FEVER `TEST300` audit, FEVER native service cost, and capstone reconciliation (`Exp9837`, `Exp9838`, `Exp9839`, `Exp9840`, `Exp9841`, `Exp9847`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9835`, `Exp9837`, and `Exp9847` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9835-contract | None; authenticate own inputs |
| exp9836-fever-admission | exp9835-contract.contract_ready_score; exp9835-contract.v830_fever_cohort_retained_score; exp9835-contract.v830_all_fever_shards_retained_score |
| exp9837-victris-laci-cop-retro | None; authenticate own inputs |
| exp9838-fever-prospective-energy | exp9836-fever-admission.fever_admission_ready_score; exp9835-contract.static_methods_ready_score; exp9835-contract.v830_qa_heads_retained_score; exp9835-contract.v829_dialogue_heads_retained_score; exp9835-contract.v828_general_heads_retained_score |
| exp9839-fever-shifted-self-learning | exp9836-fever-admission.fever_admission_ready_score; exp9835-contract.online_methods_ready_score; exp9835-contract.v830_qa_heads_retained_score |
| exp9840-fever-decision-audit | exp9836-fever-admission.fever_admission_ready_score; exp9838-fever-prospective-energy.fever_static_predictions_ready_score; exp9839-fever-shifted-self-learning.fever_online_predictions_ready_score |
| exp9841-fever-complete-cost | exp9835-contract.v826_runtime_retained_score; exp9838-fever-prospective-energy.fever_static_predictions_ready_score; exp9839-fever-shifted-self-learning.fever_online_predictions_ready_score |
| exp9842-fever-rust-parity | exp9836-fever-admission.fever_admission_ready_score; exp9838-fever-prospective-energy.fever_static_predictions_ready_score |
| exp9843-prmbench-cohort-authority | exp9835-contract.contract_ready_score |
| exp9844-prmbench-logits-a | exp9835-contract.v826_runtime_retained_score; exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score |
| exp9845-prmbench-logits-b | exp9835-contract.v826_runtime_retained_score; exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score |
| exp9846-prmbench-logits-c | exp9835-contract.v826_runtime_retained_score; exp9843-prmbench-cohort-authority.prmbench_cohort_authority_ready_score |
| exp9847-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9835 through Exp9847, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9835-contract | results/experiment_9835_v831_contract.json |
| 2 | 1 | exp9836-fever-admission | results/experiment_9836_v831_fever_admission.json |
| 3 | 1 | exp9837-victris-laci-cop-retro | results/experiment_9837_v831_victris_laci_cop_retro.json |
| 4 | 2 | exp9838-fever-prospective-energy | results/experiment_9838_v831_fever_prospective_energy.json |
| 5 | 2 | exp9839-fever-shifted-self-learning | results/experiment_9839_v831_fever_shifted_self_learning.json |
| 6 | 2 | exp9840-fever-decision-audit | results/experiment_9840_v831_fever_decision_audit.json |
| 7 | 3 | exp9841-fever-complete-cost | results/experiment_9841_v831_fever_complete_cost.json |
| 8 | 3 | exp9842-fever-rust-parity | results/experiment_9842_v831_fever_rust_parity.json |
| 9 | 4 | exp9843-prmbench-cohort-authority | results/experiment_9843_v831_prmbench_cohort_authority.json |
| 10 | 4 | exp9844-prmbench-logits-a | results/experiment_9844_v831_prmbench_logits_a.json |
| 11 | 4 | exp9845-prmbench-logits-b | results/experiment_9845_v831_prmbench_logits_b.json |
| 12 | 4 | exp9846-prmbench-logits-c | results/experiment_9846_v831_prmbench_logits_c.json |
| 13 | 4 | exp9847-capstone | results/experiment_9847_v831_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py --strict`, `audit_roadmap_gates.py`, `canonical_url_lint.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.831
milestone_title: V830 Retained All-3 FEVER Gold Evidence Shards & L_pad=512 Runtime, Clean 900-Item FEVER Admission & Sealed
  TEST300 Pure-CAL150 Fixed-Sequence Clopper-Pearson/SAFER/SCoRE/SCRC Energy & Grounded Transfer Audit, Shifted Self-Learning
  (qa->fever), FEVER Native Service Cost & Pure-Rust Parity, PRMBench Step-Level Reasoning Authority & 3-Shard Logits, and
  Victris v32
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9835-contract
  title: 'Exp9835: Qualify 13-task V831 contract with read-only historical_contract_inputs.py (V780-V830 isolation) and retain
    Exp9774 runtime, Exp9830 FEVER Gold cohort, all 3 passed FEVER shards (Exp9831-Exp9833), Exp9825 QA heads, Exp9812 dialogue
    heads, and Exp9799 general heads'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9835_v831_contract.json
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
  prompt: "CONTEXT:\nV830 (2026.12.830) completed all 13 tasks cleanly in 169.9 min with zero adversarial flags (results/operational_retro_2026_12_830.json,\
    \ sha256:c32dd09fe757d256e3b27ec6e44cdbe624120b2b5705c740becc9e7109fbe738).\nAll passed V830 assets and retained runtime\
    \ now on disk:\n- Preserved V830 design: openspec/change-proposals/research-roadmap-v830-preserved-20261205.md (sha256:5da12b129e94961fb27b70f55ba56d3e72c9608f8a12dcd79c836ed010b7bc3e)\n\
    - Preserved V830 queue: openspec/change-proposals/research-roadmap-v830-queue-preserved-20261205.yaml (sha256:33d61235af3a8cfed9b1d58abc5b77286c56358d7e1dd1f64b859f4c2d460314)\n\
    - V830 contract inputs: openspec/change-proposals/v830-contract-inputs.json (sha256:b71a38cbd0a11c152bcc7da009c1023d70c6ac10392dc9680c1821b7b9f8479c)\n\
    - V830 capstone inputs: openspec/change-proposals/v830-capstone-inputs.json (sha256:573f5975217943f838b7722f076883e5823577ee4b5baaac6ea3484a9e44f969)\n\
    - Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9799 HaluEval/general static heads: results/experiment_9799_v828_prospective_contrastive_energy.json (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d)\n\
    - Exp9812 HaluEval/dialogue static heads: results/experiment_9812_v829_dialogue_prospective_energy.json (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711)\n\
    - Exp9822 V830 contract: results/experiment_9822_v830_contract.json (sha256:d95a879bb808b15832277bfec62240f93b909a12d4d0479fc4964b160ff2aa4a)\n\
    - Exp9825 HaluEval/qa static heads: results/experiment_9825_v830_qa_prospective_energy.json (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a,\
    \ fitted_heads sha256:acabf2deea71ca2187cf8af0d2e63a29f7d36ed5ab097bd057ddbd2582632246)\n- Exp9827 QA TEST300 audit (honest\
    \ null at >0.99 ceiling, +77.08pp grounded transfer, SAFER/SCoRE beat Hoeffding at alpha=0.2): results/experiment_9827_v830_qa_decision_audit.json\
    \ (sha256:2fea4664c8e3977687a2273e4432ebfaca21d87aaf552e7a813c442dac04cf33)\n- Exp9828 QA native cost: results/experiment_9828_v830_qa_complete_cost.json\
    \ (sha256:cfb7e90456b64df4c2cdaddab0c5c7c8e89fd41c63ebd8ad6cdfcb1bf182092f)\n- Exp9829 TAUTOLOGY-clean pure-Rust QA parity:\
    \ results/experiment_9829_v830_qa_rust_parity.json (sha256:355e962e617579a619db32d7c3769a15a702f2e9545bd7948d5510cf5dc4a24d)\n\
    - Exp9830 FEVER Gold Evidence cohort: results/experiment_9830_v830_fever_gold_cohort_authority.json (sha256:96ccf28e3269135b419ff03b05c229e4aa89b6badea72547599b8f12d4e60f3e,\
    \ evaluator_labels sha256:a033d1d15121e6b7930f75bdfbdb8afa53e319e13e692b912ecd5973a6ee5093 strictly unopened)\n- Exp9831\
    \ FEVER Shard A: results/experiment_9831_v830_fever_logits_a.json (sha256:1e8868be702bfd84fdfd109b12542ef56e377014e854db7be9395e72119cd61c)\n\
    - Exp9832 FEVER Shard B: results/experiment_9832_v830_fever_logits_b.json (sha256:c4c96309956ef02add475fce01d5dfd9ea67b6242d7f809a37c787b4d0444cc4)\n\
    - Exp9833 FEVER Shard C: results/experiment_9833_v830_fever_logits_c.json (sha256:301aec977c09c8fd9f71fcfa341e3b87fe592e748a9ec85f8d5d7cd0ee66c106)\n\
    - Exp9834 V830 capstone: results/experiment_9834_v830_capstone.json (sha256:0240f504291f9a490f5101ffa5ac6b4a8089bf083e4218fdf46725cce757b70d)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v830_contract.py and python/carnot/reporting/v830_contract_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9822_v830_contract.py (READ-ONLY)\n- openspec/change-proposals/v830-contract-inputs.json\
    \ (READ-ONLY)\n- python/carnot/reporting/historical_contract_inputs.py (READ-ONLY — DO NOT MODIFY THIS FILE)\n- openspec/change-proposals/research-roadmap-vNEXT.md\
    \ and research-roadmap.yaml (active V831 contract after activation)\n\nTASK:\nQualify the 13-task V831 (2026.12.831) contract\
    \ (Exp9835-Exp9847), preserve V780-V830 lineage data-driven in openspec/change-proposals/v831-contract-inputs.json without\
    \ modifying historical_contract_inputs.py or any pre-existing shared module, and directly retain all eight passed upstream\
    \ assets (Exp9774 runtime, Exp9830 FEVER cohort, Exp9831-Exp9833 all three FEVER shards, Exp9825 QA heads, Exp9812 dialogue\
    \ heads, and Exp9799 general heads) so V831 saves ~115 min of duplicate GPU work.\n1. CRITICAL NON-MUTATION RULE: Do NOT\
    \ edit python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared Python module. Create ONLY new\
    \ V831-owned files:\n   - python/carnot/reporting/v831_contract.py\n   - python/carnot/reporting/v831_contract_evidence.py\n\
    \   - scripts/experiments/experiment_9835_v831_contract.py\n   - openspec/change-proposals/v831-contract-inputs.json\n\
    \   - tests/python/test_v831_contract_9835.py\n2. Authenticate byte-exact parity between openspec/change-proposals/research-roadmap-vNEXT.md\
    \ embedded YAML and the active V831 queue (with rollover-safe preserved-archive lookup when V832 later activates), verify\
    \ exact 13-task list Exp9835-Exp9847, verify every downstream gated_on field matches an upstream REQUIRED ARTIFACT FIELD,\
    \ and assert milestone==\"2026.12.831\".\n3. Authenticate and directly retain all eight passed upstream assets by SHA256:\n\
    \   - Exp9774 L_pad=512 GPU1 runtime (v826_runtime_retained_score=1)\n   - Exp9830 FEVER Gold Evidence cohort with evaluator_labels.json\
    \ strictly unopened (v830_fever_cohort_retained_score=1)\n   - Exp9831, Exp9832, and Exp9833 FEVER Shards A/B/C with 0.0\
    \ spot-check error and 0 label access (v830_all_fever_shards_retained_score=1)\n   - Exp9825 QA fitted heads (v830_qa_heads_retained_score=1),\
    \ Exp9812 dialogue fitted heads (v829_dialogue_heads_retained_score=1), and Exp9799 general fitted heads (v828_general_heads_retained_score=1)\n\
    \   - V830 lineage including Exp9834 capstone and preserved V830 design/queue (v830_lineage_retained_score=1)\n4. Verify\
    \ static_methods_ready_score=1, online_methods_ready_score=1, source_ready_score=1, and replay_authority_ready_score=1\
    \ from authenticated V830/V831 specifications.\n5. Verify historical_contract_inputs.py is untouched via git diff / SHA256\
    \ pin and run AST-based importer inspection.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness\
    \ scores depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module\
    \ (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites\
    \ run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except\
    \ external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate\
    \ assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read\
    \ the EXISTING CODE TO READ FIRST files and emit a flushed progress line (`print(..., flush=True)`) before and after reading.\n\
    2. Create openspec/change-proposals/v831-contract-inputs.json isolating V780-V830 lineage and all eight retained upstream\
    \ SHA256 pins; print a flushed progress line.\n3. Implement python/carnot/reporting/v831_contract_evidence.py and python/carnot/reporting/v831_contract.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Implement scripts/experiments/experiment_9835_v831_contract.py\
    \ and tests/python/test_v831_contract_9835.py in chunks of <=200 lines with flushed progress messages between tool calls.\n\
    5. Run all owned gating checks (pytest with 100.0 percent statement coverage, ruff check, ruff format --check, mypy --strict,\
    \ spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict) and emit a flushed progress line before and after each check.\n6. Run the time-limited post-gate health_run\
    \ (affects_gate=false), publish results/experiment_9835_v831_contract.json, and print a final flushed summary line.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9835), task_id (\"exp9835-contract\"), milestone\
    \ (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"no_model_load_v831_contract\"\
    ), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v831_contract or complete_disqualified_v831_contract.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score: integer 0/1.\n- v826_runtime_retained_score:\
    \ integer 0/1.\n- v828_general_heads_retained_score: integer 0/1.\n- v829_dialogue_heads_retained_score: integer 0/1.\n\
    - v830_qa_heads_retained_score: integer 0/1.\n- v830_fever_cohort_retained_score: integer 0/1.\n- v830_all_fever_shards_retained_score:\
    \ integer 0/1.\n- v830_lineage_retained_score: integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score:\
    \ integer 0/1.\n- online_methods_ready_score: integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- historical_contract_inputs_unmodified\
    \ (true), preserved_v830_reference, retained_exp9774_reference, retained_exp9799_reference, retained_exp9812_reference,\
    \ retained_exp9825_reference, retained_exp9830_reference, retained_exp9831_reference, retained_exp9832_reference, retained_exp9833_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9835_v831_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9836-fever-admission
  title: 'Exp9836: Admit all 900 unexposed FEVER Gold Evidence dual-pass items from retained Shards A/B/C (Exp9831 + Exp9832
    + Exp9833), cold-recompute 90 raw logit pairs (diff<=1e-12), and publish unified static and online views without opening
    labels'
  phase: 1
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9836_v831_fever_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9835-contract
  gated_on:
  - upstream: exp9835-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: v830_fever_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: v830_all_fever_shards_retained_score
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
  prompt: "CONTEXT:\nExp9830 sealed 900 unexposed copenlu/fever_gold_evidence claims (450 SUPPORTS / 450 REFUTES, max_total_tokens=305\
    \ <= 512, TRAIN450/CAL150/TEST300, evaluator_labels.json strictly unopened). Exp9831, Exp9832, and Exp9833 collected all\
    \ three deterministic GPU1 dual-pass shards (0:300, 300:600, 600:900; 1,800 live forwards, 90 raw .npy logit pairs, 0.0\
    \ spot-check error, 0 label access) and Exp9835 retained them by SHA256.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/qa_admission_9823.py\
    \ and scripts/experiments/experiment_9823_v830_qa_admission.py (READ-ONLY)\n- results/experiment_9830_v830_fever_gold_cohort_authority.json\n\
    - results/experiment_9831_v830_fever_logits_a.json, experiment_9832_v830_fever_logits_b.json, experiment_9833_v830_fever_logits_c.json\n\
    - results/experiment_9835_v831_contract.json\n\nTASK:\nAdmit all 900 FEVER Gold Evidence dual-pass items without opening\
    \ evaluator_labels.json, verify exact float64 cold recomputation across all 90 archived raw .npy logit pairs (max_abs_recompute_diff\
    \ <= 1e-12), and publish hashed unified static (TRAIN450/CAL150/TEST300) and online (STREAM450 ordered by answer length\
    \ then selection order, 15 blocks of 30) feature views.\n1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py\
    \ or Exp9823 modules):\n   - python/carnot/reporting/fever_admission_9836.py\n   - scripts/experiments/experiment_9836_v831_fever_admission.py\n\
    \   - tests/python/test_fever_admission_9836.py\n2. Authenticate Exp9835 retention, Exp9830 public roster/seal, and Exp9831-Exp9833\
    \ shard manifests by SHA256. Confirm zero duplicate IDs, exact 900-item coverage, exact 450/150/300 role counts, finite\
    \ float64 features across all Exp9830 preregistered formulas (M_t, D_t, E_tok_t, nll_t, entropy_t, ctx deltas), and label_access_count\
    \ == 0.\n3. Cold-recompute all 90 archived raw dual-pass .npy logit pairs (30 per shard) in float64 from raw logits and\
    \ verify max_abs_recompute_diff <= 1e-12 across every feature.\n4. Emit explicit target_model=\"not_applicable_no_model_load\"\
    , MODEL_SPECS=[], monotonic phase_timings_s, runner_identity, per_unit_rows (90 recomputed pairs + 3 shard rows), and\
    \ hashed static/online view sidecars.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores\
    \ depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module (verified\
    \ via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER\
    \ gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external\
    \ Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n\
    - Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read Exp9823 admission\
    \ code and Exp9830-Exp9835 artifacts; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/fever_admission_9836.py\
    \ and scripts/experiments/experiment_9836_v831_fever_admission.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write tests/python/test_fever_admission_9836.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n4. Run the 900-item admission and 90-pair float64 cold recompute, emitting a flushed progress\
    \ line every 15 raw pairs and at every phase boundary.\n5. Run all owned gating checks (pytest 100.0 percent statement\
    \ coverage, ruff, format, mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0,\
    \ verdict_row_consistency_lint --strict), then the post-gate health_run, and publish results/experiment_9836_v831_fever_admission.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9836), task_id (\"exp9836-fever-admission\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v831_fever_admission\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v831_fever_admission\
    \ or complete_disqualified_v831_fever_admission.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - fever_admission_ready_score: integer 0/1.\n- item_count (900), raw_pair_recompute_count (90), max_abs_recompute_diff,\
    \ label_access_count (0), static_view_reference, online_view_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9836_v831_fever_admission.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9837-victris-laci-cop-retro
  title: 'Exp9837: Advance Victris continuous self-learning (FR-11) to v32_exp9837 with Locally Adaptive Conformal Inference
    (LACI, 2611.36016), Conformal Optimistic Prediction (COP, 2512.07770, ICLR 2026), Retrospective-Adjustment OCP (2511.04275),
    and 32-Gen Conformal Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9837_v831_victris_laci_cop_retro.json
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
  prompt: "CONTEXT:\nExp9824 qualified Victris v31_exp9824 cleanly (victris_v31_ready_score=1, max_tick_ms=1.6508 <= 1000ms,\
    \ 31 generations, offline null because arena-sim wheel is optional).\nThree verified 2025-2026 online conformal methods\
    \ from our V831 literature scan advance FR-11 continuous self-learning under non-stationary opponent and regime shifts:\n\
    1. Locally Adaptive Conformal Inference (LACI, arXiv:2611.36016, Sanchela & Anand, Nov 2026): tracks short-window local\
    \ miscoverage to prevent local operational collapse that global ACI misses.\n2. Conformal Optimistic Prediction (COP,\
    \ arXiv:2512.07770, Wu et al., ICLR 2026): exploits estimated nonconformity score CDFs for tighter action intervals when\
    \ shift patterns are predictable while retaining adversarial fallback guarantees.\n3. Retrospective-Adjustment OCP (arXiv:2511.04275,\
    \ Ohn et al., 2026): updates recent calibration residuals retroactively via leave-one-out alignment for faster recovery\
    \ after abrupt regime shifts.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/victris_safer_continual_cal_9824.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9824_v830_victris_safer_continual_cal.py (READ-ONLY)\n- results/experiment_9824_v830_victris_safer_continual_cal.json\n\
    \nTASK:\nAdvance Victris FR-11 continuous self-learning from v31_exp9824 to v32_exp9837 without modifying any older Victris\
    \ modules.\n1. Create ONLY new V831-owned files:\n   - python/carnot/victris/victris_laci_cop_retro_9837.py\n   - scripts/experiments/experiment_9837_v831_victris_laci_cop_retro.py\n\
    \   - tests/python/test_victris_laci_cop_retro_9837.py\n2. Implement LACI local-window coverage tracker (2611.36016),\
    \ COP optimistic score-CDF interval shrinker with adversarial fallback (2512.07770), and Retrospective-Adjustment OCP\
    \ LOO residual realignment (2511.04275) alongside 32-generation Conformal Elo tracking across synthetic regime-shift fixtures.\n\
    3. Enforce ONLY the external Victris 1000 ms reply budget gate (max_tick_ms <= 1000.0 ms). Never add internal sub-millisecond\
    \ timing assertions.\n4. Keep claim scope strictly honest: if the optional arena-sim wheel is not installed, emit verdict_class=\"\
    null\", arena_sim_installed=false, arena_strength_established=false, heldout_matches_played=0, and victris_v32_ready_score=1\
    \ (when all owned gates pass cleanly). If arena-sim is installed, run real held-out matches and report exact rows.\n\n\
    VALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created\
    \ or changed in this task plus every existing test importing a changed module (verified via Python AST import inspection,\
    \ never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a time-limited\
    \ non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply budget and\
    \ process safety / fabrication checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\"\
    \ in the published artifact.\n\nCONCRETE STEPS:\n1. Read Exp9824 Victris module and artifact; emit a flushed progress\
    \ line before and after reading.\n2. Write python/carnot/victris/victris_laci_cop_retro_9837.py and scripts/experiments/experiment_9837_v831_victris_laci_cop_retro.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write tests/python/test_victris_laci_cop_retro_9837.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run all 32-generation offline shift\
    \ fixtures and tick-budget checks, printing a flushed progress line at every 8 generations and phase boundary.\n5. Run\
    \ all owned gating checks (pytest 100.0 percent statement coverage, ruff, format, mypy --strict, spec coverage, AST importer\
    \ check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then the post-gate\
    \ health_run, and publish results/experiment_9837_v831_victris_laci_cop_retro.json.\n- Emit a flushed progress line (`print(...,\
    \ flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess,\
    \ benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write\
    \ any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement\
    \ by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9837), task_id\
    \ (\"exp9837-victris-laci-cop-retro\"), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_victris_v32\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_null_victris_v32_laci_cop_retro\
    \ or complete_positive_victris_v32_laci_cop_retro or complete_disqualified_victris_v32_laci_cop_retro.\n- verdict_class:\
    \ null | positive | disqualified | blocked | partial.\n- victris_v32_ready_score: integer 0/1.\n- max_tick_ms, external_1000ms_budget_passed,\
    \ generations_evaluated (32), arena_sim_installed, arena_strength_established, heldout_matches_played, laci_summary_2611_36016,\
    \ cop_summary_2512_07770, retrospective_ocp_summary_2511_04275, conformal_elo_summary, fixture_utility_rows, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9837_v831_victris_laci_cop_retro.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9838-fever-prospective-energy
  title: 'Exp9838: Fit and seal 12 prospective calibrated FEVER Gold Evidence static & 3-source transfer arms (qa/dialogue/general->fever)
    on TRAIN450/CAL150, adding Zero-Leakage Pure-CAL150 (5-fold OOF TRAIN450 temperature) + Fixed-Sequence Clopper-Pearson
    (FST-CP, PriceCheck 2609.37493) alongside SAFER/SCoRE/SCRC strictly before TEST300 access'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9838_v831_fever_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  requires:
  - exp9835-contract
  - exp9836-fever-admission
  gated_on:
  - upstream: exp9836-fever-admission
    artifact_field: fever_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9835-contract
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
  prompt: "CONTEXT:\nThis task fulfills the CLAUDE.md Energy-Based Calibrated-Decision Training Floor on Carnot's first non-HaluEval\
    \ corpus: 50/50-balanced Wikipedia fact verification copenlu/fever_gold_evidence (Exp9830 + Exp9836, 900 claims: TRAIN450\
    \ / CAL150 / TEST300).\nV830 forensic audit (Exp9825 + Exp9827) exposed two exact certification gaps we solve directly\
    \ here while preserving Exp9830's preregistered protocol intact:\n1. Bonferroni-101 cliff at alpha=0.1: On HaluEval/qa\
    \ CAL150, 0/69 errors gave unadjusted Clopper-Pearson upper risk 0.0425 << 0.10, yet dividing delta=0.05 by 101 grid points\
    \ raised it to 0.1044 > 0.10. Fixed-Sequence Testing Clopper-Pearson (FST-CP, motivated by PriceCheck arXiv:2609.37493\
    \ and LTT) tests pre-registered nested thresholds sequentially from strictest upward (stopping at first failure) with\
    \ exact FWER control at delta=0.05 and factor 1 (zero 101x Bonferroni penalty).\n2. CAL150 temperature-selection reuse:\
    \ Reusing CAL150 for temperature selection forced Exp9827 to disclaim an independent target certificate. By fitting a\
    \ parallel Zero-Leakage Pure-CAL150 variant whose temperature is chosen strictly inside TRAIN450 via deterministic 5-fold\
    \ out-of-fold CV (ZERO CAL150 access during fitting or temperature choice), CAL150 stays strictly exchangeable with TEST300\
    \ so FST-CP, SAFER, and SCoRE yield Carnot's first leakage-free finite-sample selective-risk certificate.\n\nEXISTING\
    \ CODE TO READ FIRST:\n- python/carnot/reporting/qa_prospective_energy_9825.py and scripts/experiments/experiment_9825_v830_qa_prospective_energy.py\
    \ (READ-ONLY)\n- results/experiment_9830_v830_fever_gold_cohort_authority.json (exact preregistered_protocol)\n- results/experiment_9836_v831_fever_admission.json\n\
    - results/experiment_9825_v830_qa_prospective_energy.json, experiment_9812_v829_dialogue_prospective_energy.json, experiment_9799_v828_prospective_contrastive_energy.json\n\
    \nTASK:\nFit and seal 12 prospective calibrated arms on admitted FEVER TRAIN450/CAL150 strictly BEFORE any access to TEST300\
    \ labels (test300_labels_accessed=false, test300_label_access_count=0):\n1. Create ONLY new V831-owned files (do NOT modify\
    \ historical_contract_inputs.py or Exp9825 files):\n   - python/carnot/reporting/fever_prospective_energy_9838.py\n  \
    \ - scripts/experiments/experiment_9838_v831_fever_prospective_energy.py\n   - tests/python/test_fever_prospective_energy_9838.py\n\
    2. Preserve Exp9830's exact preregistered L-BFGS-B objective (mean binary logloss + 0.005*sum(nonintercept theta**2),\
    \ ftol=1e-12, gtol=1e-7, maxiter=2000), feature lists, and CAL150 temperature grid [0.5, 1, 2, 4] across the 8 FEVER-trained\
    \ arms + 4 zero-shot transfer arms (12 total):\n   - FEVER-trained (8): localized_contrastive_energy (primary), probability_length_rich\
    \ (fair primary control), legacy_raw_energy, combined_rich, kan_tsl_energy (2503.01195), svgp_kan_energy (2512.05306),\
    \ energy_donor, prevalence.\n   - Multi-source zero-shot transfer (4): frozen_qa_localized_transfer (V830 Exp9825), frozen_qa_combined_transfer\
    \ (V830 Exp9825), frozen_dialogue_localized_transfer (V829 Exp9812), frozen_general_localized_transfer (V828 Exp9799).\n\
    3. Compute BOTH certification lanes strictly on CAL150:\n   - Lane A (Exp9830 preregistered CAL-temp lane, descriptive_only=true,\
    \ target_certificate_claimed=false): SAFER Clopper-Pearson (Bonferroni-101), SCoRE Eq4.1 e-value (2603.24704), PAC betting\
    \ comparison, legacy Hoeffding SCRC (2512.12844), plus FST-CP on the pre-registered ascending threshold sequence (tau\
    \ in [0.01, 0.02, ..., 0.50], stopping at first failure).\n   - Lane B (Zero-Leakage Pure-CAL150 lane for the 4 core FEVER-trained\
    \ arms: localized_contrastive_energy, probability_length_rich, combined_rich, kan_tsl_energy): select temperature strictly\
    \ by deterministic 5-fold stratified OOF logloss inside TRAIN450 ONLY (zero CAL150 access during fit or temperature choice;\
    \ assert cal150_touched_before_cert==false). Then run FST-CP (PriceCheck 2609.37493, exact Clopper-Pearson upper bound\
    \ at delta=0.05 with zero Bonferroni tax, stopping at first non-certifiable threshold), SAFER Clopper-Pearson (Bonferroni-101),\
    \ and SCoRE e-value on untouched CAL150 for alpha in [0.1, 0.2, 0.4]. Seal all Lane B predictions and thresholds alongside\
    \ Lane A.\n4. Also log TECP (2509.00461), EPR/HalluField, and Tail-CRC (Nov 2026) upper-tail diagnostics strictly on TRAIN450/CAL150.\
    \ Seal all 900-item and TEST300 predictions with SHA256 before completion.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read Exp9825 code and Exp9830/Exp9836 artifacts; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/fever_prospective_energy_9838.py\
    \ and scripts/experiments/experiment_9838_v831_fever_prospective_energy.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n3. Write tests/python/test_fever_prospective_energy_9838.py in chunks of <=200 lines (including\
    \ explicit unit tests proving zero TEST300 label access and zero CAL150 access before Lane B certification) with flushed\
    \ progress messages between tool calls.\n4. Run fitting, 5-fold OOF TRAIN450 temperature selection, CAL150 Lane A & Lane\
    \ B certification, and SHA256 sealing, printing a flushed progress line at each arm and phase boundary.\n5. Run all owned\
    \ gating checks (pytest 100.0 percent statement coverage, ruff, format, mypy --strict, spec coverage, AST importer check,\
    \ cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then the post-gate health_run,\
    \ and publish results/experiment_9838_v831_fever_prospective_energy.json.\n- Emit a flushed progress line (`print(...,\
    \ flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess,\
    \ benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write\
    \ any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement\
    \ by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9838), task_id\
    \ (\"exp9838-fever-prospective-energy\"), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v831_fever_static\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed,\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_positive_v831_fever_prospective_static or complete_disqualified_v831_fever_prospective_static.\n- verdict_class:\
    \ positive | disqualified | blocked | null | partial.\n- fever_static_predictions_ready_score: integer 0/1.\n- primary_arm\
    \ (\"localized_contrastive_energy\"), test300_labels_accessed (false), test300_label_access_count (0), cal150_touched_before_pure_cert\
    \ (false), fitted_heads_reference, prediction_seal_reference, test_prediction_reference, full_prediction_reference, safer_clopper_pearson_cal150_summary,\
    \ score_evalue_cal150_summary, scrc_cal150_certification_2512_12844, pure_cal150_fst_cp_summary, pure_cal150_oof_temperatures,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9838_v831_fever_prospective_energy.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9839-fever-shifted-self-learning
  title: 'Exp9839: Run cross-corpus shifted FR-11 continuous self-learning (V830 HaluEval/qa prior -> FEVER Gold STREAM450,
    15 delayed blocks, full-vector adaptive_kan_tsl_refit) with real E2E-020 exit-73 crash recovery and non-interfering V831
    (LACI/COP/Retrospective-OCP/PriceCheck) + V830-V825 shadows'
  phase: 2
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9839_v831_fever_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  requires:
  - exp9835-contract
  - exp9836-fever-admission
  gated_on:
  - upstream: exp9836-fever-admission
    artifact_field: fever_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9835-contract
    artifact_field: v830_qa_heads_retained_score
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
  prompt: "CONTEXT:\nV829 Exp9814 achieved a decisive FR-11 shifted self-learning win on HaluEval/dialogue (+7.60pp AUROC\
    \ over matched online control), and V830 Exp9826/Exp9827 proved full-vector adaptive_kan_tsl_refit cured V829's 1D stall\
    \ (+4.29pp AUROC, +0.0640 Brier) while HaluEval/qa saturated at >0.99.\nNow Exp9839 tests genuine cross-corpus domain\
    \ shift OUTSIDE HaluEval: starting from V830's frozen HaluEval/qa prior (Exp9825 fitted_heads) and adapting causally across\
    \ 15 delayed blocks of 30 FEVER Gold Evidence claims (STREAM450 = FEVER TRAIN450 ordered by answer length then selection\
    \ order, CAL150 non-increase acceptance guard, strictly zero FEVER TEST300 label access).\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/qa_shifted_self_learning_9826.py and scripts/experiments/experiment_9826_v830_qa_shifted_self_learning.py\
    \ (READ-ONLY)\n- results/experiment_9830_v830_fever_gold_cohort_authority.json\n- results/experiment_9836_v831_fever_admission.json\n\
    - results/experiment_9825_v830_qa_prospective_energy.json (frozen QA prior)\n\nTASK:\nExecute causal delayed-block FR-11\
    \ continuous self-learning under cross-corpus shift (V830 HaluEval/qa -> FEVER Gold Evidence STREAM450) with strict module\
    \ isolation (DO NOT import Exp9838's static module — own local cohort helpers so both zero-importer gates stay green!).\n\
    1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py or Exp9826/Exp9838 files):\n   - python/carnot/reporting/fever_shifted_self_learning_9839.py\n\
    \   - scripts/experiments/experiment_9839_v831_fever_shifted_self_learning.py\n   - tests/python/test_fever_shifted_self_learning_9839.py\n\
    2. Evaluate all 9 online arms identically to Exp9826 (predict entire block b before releasing block b labels; accept update\
    \ iff CAL150 logloss does not increase; strictly zero TEST300 label access):\n   - adaptive_localized_energy, adaptive_probability_length_rich,\
    \ adaptive_kan_tsl_refit, adaptive_kan_tsl_1d_legacy, adaptive_scale_bias, adaptive_highdim_spline, frozen_qa_prior, frozen_qa_probability_prior,\
    \ frozen_fever_prevalence.\n3. Run a real fresh-subprocess E2E-020 exit-73 mid-stream crash at block 7 and verify bit-exact\
    \ 0.0 resume diff vs uninterrupted execution across all 15 blocks and final TEST300 predictions.\n4. Log non-interfering\
    \ V831 shadows (LACI 2611.36016 local-window miscoverage tracker, COP 2512.07770 optimistic interval width, Retrospective-OCP\
    \ 2511.04275 LOO residual shift, PriceCheck 2609.37493 FST-CP tracking) plus carried V830-V825 shadows (Continual Calibration\
    \ Replay 2604.23987, Conformity Shift 2609.04445, SCoRE/CSA e-process) into a hashed sidecar.\n5. Seal all 15-block stream\
    \ traces and frozen post-stream TEST300 predictions by SHA256. Emit verdict_class=\"null\" (pre-audit online stream; scientific\
    \ efficacy is audited once in Exp9840).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness\
    \ scores depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module\
    \ (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites\
    \ run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except\
    \ external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate\
    \ assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read\
    \ Exp9826 code and Exp9830/Exp9836/Exp9825 artifacts; emit a flushed progress line before and after reading.\n2. Write\
    \ python/carnot/reporting/fever_shifted_self_learning_9839.py and scripts/experiments/experiment_9839_v831_fever_shifted_self_learning.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write tests/python/test_fever_shifted_self_learning_9839.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run the 15-block causal stream, real\
    \ subprocess exit-73 crash-recovery verification, and SHA256 sealing, printing a flushed progress line every 3 blocks\
    \ and at each phase boundary.\n5. Run all owned gating checks (pytest 100.0 percent statement coverage, ruff, format,\
    \ mypy --strict, spec coverage, AST importer check confirming zero import of Exp9838, cold replay, adversarial_verify\
    \ --json max_severity==0, verdict_row_consistency_lint --strict), then the post-gate health_run, and publish results/experiment_9839_v831_fever_shifted_self_learning.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9839), task_id (\"exp9839-fever-shifted-self-learning\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v831_fever_online\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_null_v831_fever_shifted_learning\
    \ or complete_disqualified_v831_fever_shifted_learning.\n- verdict_class: null | disqualified | blocked | positive | partial.\n\
    - fever_online_predictions_ready_score: integer 0/1.\n- block_count (15), test300_labels_accessed (false), test300_label_access_count\
    \ (0), crash_recovery_exit_code (73), crash_recovery_max_abs_diff (0.0), online_prediction_seal_reference, test_prediction_reference,\
    \ shadow_traces_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9839_v831_fever_shifted_self_learning.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9840-fever-decision-audit
  title: 'Exp9840: Authenticate Exp9838/Exp9839 seals, open retained Exp9830 FEVER Gold TEST300 labels once (N=300, 10,000
    paired bootstrap draws, seed=9830), audit localized_contrastive_energy (GAP-ORACLE-DISTINCT), Zero-Leakage Pure-CAL150
    FST-CP vs SAFER/SCoRE/SCRC, 3-source transfer, shifted self-learning, and 2606.29054 CRC'
  phase: 2
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9840_v831_fever_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  requires:
  - exp9836-fever-admission
  - exp9838-fever-prospective-energy
  - exp9839-fever-shifted-self-learning
  gated_on:
  - upstream: exp9836-fever-admission
    artifact_field: fever_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9838-fever-prospective-energy
    artifact_field: fever_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9839-fever-shifted-self-learning
    artifact_field: fever_online_predictions_ready_score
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
  prompt: "CONTEXT:\nExp9830's FEVER Gold Evidence TEST300 evaluator labels (evaluator_labels.json sha256:a033d1d15121e6b7930f75bdfbdb8afa53e319e13e692b912ecd5973a6ee5093)\
    \ have NEVER been opened. Exp9838 sealed all 12 static/transfer arms plus Zero-Leakage Pure-CAL150 FST-CP/SAFER/SCoRE\
    \ thresholds, and Exp9839 sealed all 9 shifted self-learning arms (qa -> fever STREAM450).\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/qa_decision_audit_9827.py and scripts/experiments/experiment_9827_v830_qa_decision_audit.py\
    \ (READ-ONLY)\n- results/experiment_9830_v830_fever_gold_cohort_authority.json\n- results/experiment_9838_v831_fever_prospective_energy.json\n\
    - results/experiment_9839_v831_fever_shifted_self_learning.json\n\nTASK:\nAuthenticate Exp9838 and Exp9839 prediction\
    \ seals strictly BEFORE opening Exp9830's evaluator_labels.json once (assert authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns\
    \ and test300_label_open_count == 1), then audit every pre-registered scientific and certification contrast honestly.\n\
    1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py or Exp9827 files):\n   - python/carnot/reporting/fever_decision_audit_9840.py\n\
    \   - scripts/experiments/experiment_9840_v831_fever_decision_audit.py\n   - tests/python/test_fever_decision_audit_9840.py\n\
    2. Run 10,000 paired bootstrap draws (seed=9830, shared draws across arms, quantile_method=\"linear\", CI95 [0.025, 0.975],\
    \ redrawing single-class draws) on independent FEVER TEST300 claims (N=300):\n   - Primary GAP-ORACLE-DISTINCT contrast:\
    \ localized_contrastive_energy vs fair probability_length_rich (prospective_energy_increment_score=1 iff both AUROC and\
    \ Brier lower CI95 > 0 AND energy accepted-risk <= control accepted-risk with nonzero accepts; otherwise honest 0).\n\
    \   - Secondary static & 3-source transfer contrasts: localized_contrastive_energy vs legacy_raw_energy/combined_rich/energy_donor/prevalence;\
    \ kan_tsl_energy & svgp_kan_energy vs probability_length_rich; frozen_qa_localized_transfer & frozen_dialogue_localized_transfer\
    \ vs frozen_general_localized_transfer and vs in-domain FEVER.\n   - Online shifted self-learning contrasts: adaptive_localized_energy\
    \ vs frozen_qa_prior and vs matched adaptive_probability_length_rich (shifted_learning_signal_score=1 iff both AUROC and\
    \ Brier lower CI95 > 0 vs matched online control; otherwise honest 0); adaptive_kan_tsl_refit vs adaptive_kan_tsl_1d_legacy.\n\
    3. Audit BOTH certification lanes on TEST300:\n   - Lane A (Exp9830 preregistered CAL-temp lane, descriptive_only=true):\
    \ SAFER Clopper-Pearson vs SCoRE Eq4.1 vs legacy Hoeffding SCRC vs FST-CP across alpha in [0.1, 0.2, 0.4].\n   - Lane\
    \ B (Zero-Leakage Pure-CAL150 lane, cal150_touched_before_cert==false): audit whether FST-CP (PriceCheck 2609.37493) breaks\
    \ the alpha=0.1 Bonferroni-101 cliff with nonzero TEST300 accepted coverage and empirical error <= 0.10 (emit pure_cal_fst_certified_alpha01_score=1\
    \ iff certified on untouched CAL150 with accepted_count > 0 and observed TEST300 accepted_error <= 0.10, else 0). State\
    \ explicitly whether any finite-sample certificate holds and preserve full scientific_limitations.\n4. Compute length-tertile\
    \ slices, 2606.29054 CRC feasibility phase diagram, V831/V830 shadow summaries, and all 300 per-unit rows (per_unit_rows\
    \ + rows).\n5. Classify verdict_class honestly: \"positive\" ONLY if independent_generalization_score==1 or shifted_learning_signal_score==1;\
    \ otherwise \"null\" (never inflate a null contrast into positive; fever_audit_complete_score=1 whenever the audit itself\
    \ executes cleanly).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY\
    \ on checks of code created or changed in this task plus every existing test importing a changed module (verified via\
    \ Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating\
    \ checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris\
    \ 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n-\
    \ Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read Exp9827 code and\
    \ Exp9830/Exp9838/Exp9839 artifacts; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/fever_decision_audit_9840.py\
    \ and scripts/experiments/experiment_9840_v831_fever_decision_audit.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n3. Write tests/python/test_fever_decision_audit_9840.py in chunks of <=200 lines with\
    \ flushed progress messages between tool calls.\n4. Authenticate seals, open FEVER TEST300 labels once, run the 10,000-draw\
    \ paired bootstrap and Lane A/B certification audits, printing a flushed progress line at each phase boundary.\n5. Run\
    \ all owned gating checks (pytest 100.0 percent statement coverage, ruff, format, mypy --strict, spec coverage, AST importer\
    \ check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then the post-gate\
    \ health_run, and publish results/experiment_9840_v831_fever_decision_audit.json.\n- Emit a flushed progress line (`print(...,\
    \ flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess,\
    \ benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write\
    \ any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement\
    \ by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9840), task_id\
    \ (\"exp9840-fever-decision-audit\"), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v831_fever_audit\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed\
    \ (9830), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n-\
    \ honest_verdict: complete_positive_v831_fever_decision_audit or complete_null_v831_fever_decision_audit or complete_disqualified_v831_fever_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- fever_audit_complete_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- independent_generalization_score: integer 0/1.\n- pure_cal_fst_certified_alpha01_score:\
    \ integer 0/1.\n- seals_authenticated_before_label_open (true), test300_label_open_count (1), test_sample_size (300),\
    \ bootstrap_draws (10000), static_arm_metrics, online_arm_metrics, paired_bootstrap_contrasts, online_bootstrap_contrasts,\
    \ cross_dataset_transfer_summary, safer_clopper_pearson_test300_summary, score_evalue_test300_summary, scrc_test300_summary_2512_12844,\
    \ pure_cal150_fst_cp_test300_summary, length_tertile_slices, crc_feasibility_phase_2606_29054, v831_shadows_summary, scientific_limitations,\
    \ deferred_reference_leads, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9840_v831_fever_decision_audit.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9841-fever-complete-cost
  title: 'Exp9841: Benchmark native flash_attn=True L_pad=512 complete-service cost on FEVER Gold Evidence across 3 fresh
    GPU1 processes (100 sealed TEST300 claims, 0.0 drift, 100 percent native-head parity, full GPU telemetry & runner selection),
    measure V831 LACI/COP/Retrospective/FST-CP overhead, and map 2026 HW leads'
  phase: 3
  track: performance
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9841_v831_fever_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: &id001
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quant: Q4_K_M
    architecture: qwen35
    role: frozen_teacher_forced_logits_only
    generated_tokens: 0
  model: sonnet
  agent_type: claude
  requires:
  - exp9835-contract
  - exp9838-fever-prospective-energy
  - exp9839-fever-shifted-self-learning
  gated_on:
  - upstream: exp9835-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9838-fever-prospective-energy
    artifact_field: fever_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9839-fever-shifted-self-learning
    artifact_field: fever_online_predictions_ready_score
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
  prompt: "CONTEXT:\nExp9828 passed native complete-service cost cleanly on HaluEval/qa (service_cost_ready_score=1, 0.0 drift,\
    \ 100 percent parity, frozen-LLM Amdahl ceiling 13.13x, full gpu_telemetry, concurrent_model_count=1, runner_selection=\"\
    single_gpu_leased_gpu1\").\nNow Exp9841 measures complete-service cost on Carnot's non-HaluEval Wikipedia fact-verification\
    \ corpus (first 100 sealed FEVER Gold TEST300 claims across 3 fresh GPU1 processes = 600 live forwards under retained\
    \ Exp9774's gpu1_fa_fp32_nographs_nb512 runtime, generated_tokens=0, inference_substrate_class=\"model_load_no_generation\"\
    ).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/qa_complete_cost_9828.py and scripts/experiments/experiment_9828_v830_qa_complete_cost.py\
    \ (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\n- results/experiment_9838_v831_fever_prospective_energy.json\
    \ and results/experiment_9839_v831_fever_shifted_self_learning.json\n\nTASK:\nMeasure end-to-end native flash_attn=True\
    \ L_pad=512 complete-service cost on FEVER Gold Evidence under exclusive GPU1 lease (CUDA_VISIBLE_DEVICES=1) and map updated\
    \ 2026 external hardware/solver leads without any local FPGA/TSU speedup claims.\n1. Create ONLY new V831-owned files\
    \ (do NOT modify historical_contract_inputs.py or Exp9828 files):\n   - python/carnot/reporting/fever_complete_cost_9841.py\n\
    \   - scripts/experiments/experiment_9841_v831_fever_complete_cost.py\n   - tests/python/test_fever_complete_cost_9841.py\n\
    2. Run 3 fresh GPU1 subprocesses on the first 100 sealed FEVER TEST300 items (200 dual-pass forwards per process = 600\
    \ live forwards total, generated_tokens=0, teacher-forced forward passes only). Verify 0.0 cross-process drift and 100.0\
    \ percent native-head probability/decision parity (within 1e-6) against Exp9838's sealed predictions.\n3. Record task-linked\
    \ nvidia-smi gpu_telemetry (utilization_gpu_pct, used_mb, free_mb, power_w, temperature_c, uuid, pid, stage), concurrent_model_count=1,\
    \ runner_selection=\"single_gpu_leased_gpu1\", and monotonic phase_timings_s (directly addressing V830 operational retro\
    \ telemetry requirements).\n4. Measure V831 guard and adaptation overhead (LACI 2611.36016, COP 2512.07770, Retrospective-OCP\
    \ 2511.04275, FST-CP 2609.37493, SAFER, SCoRE) and compute exact Amdahl ceilings (frozen_LLM vs statistics_and_heads vs\
    \ guards).\n5. Map 2026 external hardware/solver leads (division-free FPGA KAN online learning 2603.04133/2512.18921,\
    \ Multilevel KAN 2603.04827, 1M p-bit 18-FPGA 2606.25313, KANELÉ 2512.12850, FuncCode 2609.26067, BiKA 2602.23455, Embedded\
    \ RISC-V KAN 2608.00737, Extropic Z1/THRML/Thermalizers, Logical Intelligence Kona/Aleph, srigas/jaxkan, VlaDexa/burn-efficient-kan,\
    \ tchaumeny/RustIsing) with local_speedup_claim=false on every external lead.\n6. NEVER emit a blocked_* honest_verdict\
    \ after live GPU forwards; keep inference_substrate_class=\"model_load_no_generation\" and MODEL_SPECS pinned to unsloth/Qwen3.8-27B-GGUF.\n\
    \nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created\
    \ or changed in this task plus every existing test importing a changed module (verified via Python AST import inspection,\
    \ never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a time-limited\
    \ non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply budget and\
    \ process safety / fabrication checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\"\
    \ in the published artifact.\n\nCONCRETE STEPS:\n1. Read Exp9828 code and Exp9774/Exp9838/Exp9839 artifacts; emit a flushed\
    \ progress line before and after reading.\n2. Write python/carnot/reporting/fever_complete_cost_9841.py and scripts/experiments/experiment_9841_v831_fever_complete_cost.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write tests/python/test_fever_complete_cost_9841.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Acquire GPU1 lease and run the 3 fresh\
    \ GPU1 processes (100 FEVER items each), printing a flushed progress line before and after each process load and every\
    \ 25 items (~30s heartbeat).\n5. Run guard/adaptation timing, Amdahl analysis, all owned gating checks (pytest 100.0 percent\
    \ statement coverage, ruff, format, mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify\
    \ --json max_severity==0, verdict_row_consistency_lint --strict), then the post-gate health_run, and publish results/experiment_9841_v831_fever_complete_cost.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9841), task_id (\"exp9841-fever-complete-cost\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_qwen38_27b_fever_complete_cost\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS\
    \ (unsloth/Qwen3.8-27B-GGUF Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry, concurrent_model_count (1), runner_selection\
    \ (\"single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v831_fever_complete_cost or complete_disqualified_v831_fever_complete_cost.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- service_cost_ready_score: integer 0/1.\n- adaptation_cost_ready_score:\
    \ integer 0/1.\n- cost_inventory_ready_score: integer 0/1.\n- max_cross_process_drift (0.0), native_head_parity_rate (1.0),\
    \ amdahl_ceiling_summary, guard_overhead_summary, external_hardware_leads, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9841_v831_fever_complete_cost.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9842-fever-rust-parity
  title: 'Exp9842: Implement TAUTOLOGY-clean zero-unsafe pure-Rust FEVER Gold Evidence calibrated energy-head, KAN-TSL, 3-source
    transfer, Pure-CAL150 FST-CP (2609.37493), SAFER, SCoRE, and SCRC scorer in crates/carnot-core/src/bin/contrastive_energy_9842.rs
    proving <=1e-12 float64 parity across all 900 items'
  phase: 3
  track: rust_production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9842_v831_fever_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9836-fever-admission
  - exp9838-fever-prospective-energy
  gated_on:
  - upstream: exp9836-fever-admission
    artifact_field: fever_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9838-fever-prospective-energy
    artifact_field: fever_static_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9816-dialogue-rust-parity
    verdict: complete_null_v829_dialogue_rust_parity
    addressed_by: 'In V829, Exp9816 (results/experiment_9816_v829_dialogue_rust_parity.json, sha256:68435fa23ce6d2ef0df87e6264fc668e5a720da1da612984dcde98beca55f641)
      passed every technical parity and safety check (linear=5.55e-16, kan_tsl=6.66e-16, transfer=4.44e-16, decision_agreement_rate=1.0,
      scrc_decision_agreement_rate=1.0, rust_unsafe_blocks_count=0, 100.0 percent owned statement coverage, cargo test/clippy
      clean, cold_replay passed, 11.14x descriptive batch speedup). It failed solely on adversarial_verify CRITICAL: TAUTOLOGY
      because sealed_test300_max_abs_diff (a subset max over 300 of the 900 items) collided on the exact same IEEE-754 float64
      ULP (5.551115123125783e-16) as top-level max_abs_prob_diff_linear. Exp9829 eliminates overlapping top-level subset-max
      floats by emitting ONE top-level max_abs_prob_diff_all_heads and storing full per-head and per-split parity measurements
      (linear, kan_tsl, dialogue_transfer, general_transfer, sealed_test300, scrc, safer_cp, score_evalue) inside a structured
      nested parity_breakdown object plus per_unit_rows.'
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp9829 closed V829 Exp9816's TAUTOLOGY quarantine cleanly (qa_rust_parity_ready_score=1, max_abs_prob_diff_all_heads=0.0,\
    \ sealed_max_abs_prob_diff=1.39e-16, 0 unsafe blocks, zero adversarial flags) by emitting ONE top-level max_abs_prob_diff_all_heads\
    \ and placing all per-head/per-split metrics inside nested parity_breakdown.\nNow Exp9842 proves the same FR-05/FR-08/NFR-01/NFR-02\
    \ zero-unsafe pure-Rust production parity across all 900 admitted FEVER Gold Evidence claims, including the new Zero-Leakage\
    \ Pure-CAL150 FST-CP (PriceCheck 2609.37493) rule alongside SAFER, SCoRE, SCRC, and 3-source transfer heads.\n\nEXISTING\
    \ CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_9829.rs (READ-ONLY)\n- python/carnot/reporting/qa_rust_parity_9829.py\
    \ and scripts/experiments/experiment_9829_v830_qa_rust_parity.py (READ-ONLY)\n- results/experiment_9836_v831_fever_admission.json\
    \ and results/experiment_9838_v831_fever_prospective_energy.json\n\nTASK:\nImplement a TAUTOLOGY-clean, zero-unsafe pure-Rust\
    \ FEVER scorer binary and Python parity driver proving <=1e-12 float64 probability parity and 100.0 percent decision agreement\
    \ across all 900 FEVER items with zero label access.\n1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py\
    \ or Exp9829 files):\n   - crates/carnot-core/src/bin/contrastive_energy_9842.rs\n   - python/carnot/reporting/fever_rust_parity_9842.py\n\
    \   - scripts/experiments/experiment_9842_v831_fever_rust_parity.py\n   - tests/python/test_fever_rust_parity_9842.py\n\
    2. Score all 900 admitted FEVER items in Rust (float64) across linear localized_contrastive_energy, probability_length_rich,\
    \ combined_rich, KAN-TSL, 3-source transfer heads (qa/dialogue/general), and both Lane A (SAFER/SCoRE/SCRC/FST-CP) and\
    \ Lane B (Pure-CAL150 FST-CP/SAFER/SCoRE) decision rules.\n3. Verify cargo build --release --bin contrastive_energy_9842,\
    \ cargo test -p carnot-core --bin contrastive_energy_9842, cargo clippy -p carnot-core --bin contrastive_energy_9842 --\
    \ -D warnings, and rust_unsafe_blocks_count == 0.\n4. CRITICAL TAUTOLOGY-FREE SCHEMA: Emit ONLY ONE top-level float diff\
    \ metric (max_abs_prob_diff_all_heads <= 1e-12). Place all per-head, per-split, and sealed subset diffs strictly inside\
    \ the nested parity_breakdown dictionary plus per_unit_rows. Report descriptive Rust vs Python batch timing without making\
    \ wall-clock speedup a pass/fail gate.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores\
    \ depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module (verified\
    \ via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER\
    \ gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external\
    \ Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n\
    - Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read Exp9829 Rust binary\
    \ and Python driver; emit a flushed progress line before and after reading.\n2. Write crates/carnot-core/src/bin/contrastive_energy_9842.rs\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write python/carnot/reporting/fever_rust_parity_9842.py,\
    \ scripts/experiments/experiment_9842_v831_fever_rust_parity.py, and tests/python/test_fever_rust_parity_9842.py in chunks\
    \ of <=200 lines with flushed progress messages between tool calls.\n4. Build and test the Rust binary (printing flushed\
    \ progress lines before and after cargo build/test/clippy) and run full 900-item float64 parity verification.\n5. Run\
    \ all owned gating checks (pytest 100.0 percent statement coverage, ruff, format, mypy --strict, spec coverage, AST importer\
    \ check, cold replay, adversarial_verify --json max_severity==0 confirming zero TAUTOLOGY flags, verdict_row_consistency_lint\
    \ --strict), then the post-gate health_run, and publish results/experiment_9842_v831_fever_rust_parity.json.\n- Emit a\
    \ flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model\
    \ load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap\
    \ ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message\
    \ between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the\
    \ 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format\
    \ --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9842), task_id (\"exp9842-fever-rust-parity\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v831_fever_rust_parity\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v831_fever_rust_parity\
    \ or complete_disqualified_v831_fever_rust_parity.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - fever_rust_parity_ready_score: integer 0/1.\n- item_count (900), label_access_count (0), max_abs_prob_diff_all_heads,\
    \ all_rules_decision_agreement_rate (1.0), rust_unsafe_blocks_count (0), cargo_test_passed (true), cargo_clippy_passed\
    \ (true), python_batch_ms, rust_batch_ms, observed_speedup_ratio, parity_breakdown, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9842_v831_fever_rust_parity.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9843-prmbench-cohort-authority
  title: 'Exp9843: Seal 600 completely unexposed, unique-question step-level math/logic reasoning items from cached hitsmy/PRMBench_Preview
    (<=512 Qwen3.8-27B tokens on both arms, 50/50 correct/error across 8 error types, TRAIN300/CAL100/TEST200, pure-CAL100
    FST-CP preregistered, fast bounded exposure scan)'
  phase: 4
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9843_v831_prmbench_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9835-contract
  gated_on:
  - upstream: exp9835-contract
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
  prompt: "CONTEXT:\nV828-V830 evaluated HaluEval (general, dialogue, qa) and V830-V831 expanded to Wikipedia fact verification\
    \ (FEVER Gold Evidence). On HaluEval/qa, all heads saturated at >0.99 AUROC. To advance Carnot's core PRD vision (FR-12:\
    \ Verifiable Reasoning on multi-step mathematical and logical chains), Phase 4 expands to cached hitsmy/PRMBench_Preview\
    \ (/home/ianblenke/.cache/huggingface/hub/datasets--hitsmy--PRMBench_Preview/snapshots/5cc7683d0ae5797f84d7aeac0607966f277c39e1/prmbench_preview.jsonl,\
    \ sha256:3efe79ff688751369da6161635c247318611032071ee46cde6a20a95125bc966).\nDirect disk verification with the exact Qwen3.8-27B\
    \ GGUF metadata-only tokenizer (vocab_only=True, zero weights loaded) confirmed 696 unique-question single-step pairs\
    \ where BOTH original_process[idx] (correct) AND modified_process[idx] (first error step) satisfy <=512 tokens with exact\
    \ non-merged boundaries across all 8 reasoning error categories (domain_inconsistency, redundency, circular, step_contradiction,\
    \ counterfactual, confidence, deception, missing_condition), with ZERO prior exposure in results/.\n\nEXISTING CODE TO\
    \ READ FIRST:\n- python/carnot/reporting/fever_gold_cohort_authority_9830.py and scripts/experiments/experiment_9830_v830_fever_gold_cohort_authority.py\
    \ (READ-ONLY — fast 0.77s bounded corpus-only exposure scan pattern!)\n- results/experiment_9830_v830_fever_gold_cohort_authority.json\n\
    - results/experiment_9835_v831_contract.json\n\nTASK:\nSeal 600 completely unexposed, unique-question step-level reasoning\
    \ items from cached hitsmy/PRMBench_Preview (300 correct steps y=0, 300 error steps y=1; TRAIN300 / CAL100 / TEST200;\
    \ 3 balanced shards of 200 items each) with strictly unopened evaluator labels for zero-GPU auditing in V832.\n1. Create\
    \ ONLY new V831-owned files (do NOT modify historical_contract_inputs.py or Exp9830 files):\n   - python/carnot/reporting/prmbench_cohort_authority_9843.py\n\
    \   - scripts/experiments/experiment_9843_v831_prmbench_cohort_authority.py\n   - tests/python/test_prmbench_cohort_authority_9843.py\n\
    2. Candidate construction & anti-leakage eligibility:\n   - Use ONLY local cached prmbench_preview.jsonl (pin exact path\
    \ & SHA256).\n   - For each row with valid first error index idx = error_steps[0] - 1 where original_process[:idx] ==\
    \ modified_process[:idx] and original_process[idx].strip() != modified_process[idx].strip():\n     Build conditional prefix:\
    \ \"Question: {{question}}\\nPrior steps:\\n{{prefix}}\\nNext step:\" (or \"Question: {{question}}\\nNext step:\" if idx==0)\
    \ and unconditional prefix: \"Next step:\".\n     Tokenize BOTH correct step (original_process[idx]) AND error step (modified_process[idx])\
    \ with Qwen3.8-27B metadata-only tokenizer (vocab_only=True, add_bos=False, special=False, answer_range = step tokens\
    \ including tokenized leading space, excluding terminal \"\\n\", rejecting merged boundaries and requiring >=2 answer\
    \ tokens).\n     Require BOTH arms <= 512 tokens so label assignment NEVER leaks length eligibility.\n   - Deduplicate\
    \ strictly to ONE item per unique question (SHA256 of normalized question text; deterministic tie-break by SHA256(\"9843:cand:\"\
    \ + idx)).\n   - Run Exp9830's fast bounded corpus-only exposure scan (cohort/roster/manifest files only, <5s wall time,\
    \ mocked/small fixtures in tests) verifying 0 source-ID overlaps and 0 12-word prose-shingle overlaps against prior cohorts.\n\
    3. Deterministic balanced selection & role sealing BEFORE label derivation:\n   - Rank all eligible unique-question candidates\
    \ by SHA256(\"9843:rank:\" + question_sha256) ascending. Take the first 600 unique questions; assign alternating labels\
    \ (even rank -> y=0 correct step, odd rank -> y=1 error step) so TRAIN300 (0:300), CAL100 (300:400), and TEST200 (400:600)\
    \ are EACH exactly 50/50 balanced, and Shard A (0:200), Shard B (200:400), Shard C (400:600) are each 200 items (100/100\
    \ balanced).\n   - Seal public roster (NO labels), shard manifests A/B/C, and preregistered protocol BEFORE writing evaluator_labels.json\
    \ (roles_sealed_before_label_access=true, evaluator_labels_unopened=true).\n4. Preregister BOTH Exp9830's standard protocol\
    \ AND Zero-Leakage Pure-CAL100 (5-fold OOF TRAIN300 temperature + Fixed-Sequence Clopper-Pearson FST-CP 2609.37493 alongside\
    \ SAFER/SCoRE/SCRC, plus Tail-CRC Nov 2026 diagnostics and 10,000 paired bootstrap draws with seed=9843) for V832.\n5.\
    \ Emit explicit tokenizer-metadata target_model (hf_id=\"unsloth/Qwen3.8-27B-GGUF\", role=\"gguf_tokenizer_metadata_only\"\
    , inference_invoked=false, inference_weights_loaded=false) and MODEL_SPECS=[].\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read Exp9830 code and artifact; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/prmbench_cohort_authority_9843.py\
    \ and scripts/experiments/experiment_9843_v831_prmbench_cohort_authority.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n3. Write tests/python/test_prmbench_cohort_authority_9843.py in chunks of <=200 lines\
    \ with flushed progress messages between tool calls.\n4. Run bounded exposure scan, metadata-only tokenization, role sealing,\
    \ and evaluator label sealing, printing a flushed progress line at every phase boundary.\n5. Run all owned gating checks\
    \ (pytest 100.0 percent statement coverage, ruff, format, mypy --strict, spec coverage, AST importer check, cold replay,\
    \ adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then the post-gate health_run, and\
    \ publish results/experiment_9843_v831_prmbench_cohort_authority.json.\n- Emit a flushed progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess, benchmark, test\
    \ suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over\
    \ 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by\
    \ 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9843), task_id\
    \ (\"exp9843-prmbench-cohort-authority\"), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v831_prmbench_authority\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (tokenizer metadata dict bound to unsloth/Qwen3.8-27B-GGUF with inference_invoked=false, inference_weights_loaded=false),\
    \ generated_tokens (0), verifier_is_oracle (false), random_seed (9843), reproducibility_checksum, methodology, runner_identity,\
    \ phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v831_prmbench_cohort_authority\
    \ or complete_disqualified_v831_prmbench_cohort_authority.\n- verdict_class: positive | disqualified | blocked | null\
    \ | partial.\n- prmbench_cohort_authority_ready_score: integer 0/1.\n- item_count (600), eligible_candidate_count, max_total_tokens,\
    \ source_id_overlap_count (0), prose_shingle_overlap_count (0), roles_sealed_before_label_access (true), evaluator_labels_unopened\
    \ (true), exposure_scan_files_checked, exposure_scan_wall_time_s, category_counts, public_roster_reference, shard_a_reference,\
    \ shard_b_reference, shard_c_reference, seal_reference, evaluator_labels_reference, preregistered_protocol, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9843_v831_prmbench_cohort_authority.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9844-prmbench-logits-a
  title: 'Exp9844: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9843 PRMBench_Preview Shard
    A (items 0:200, 400 GPU1 forwards, 20 raw .npy pairs, profiled telemetry)'
  phase: 4
  track: data_collection
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9844_v831_prmbench_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9835-contract
  - exp9843-prmbench-cohort-authority
  gated_on:
  - upstream: exp9835-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9843-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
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
  prompt: "CONTEXT:\nExp9843 sealed 600 completely unexposed unique-question step-level reasoning items from hitsmy/PRMBench_Preview\
    \ (<=512 tokens, 3 shards of 200 items each, evaluator_labels.json strictly unopened). Exp9835 retained Exp9774's qualified\
    \ deterministic GPU1 runtime (gpu1_fa_fp32_nographs_nb512, flash_attn=True, L_pad=512, 0/200 glitches, 0.0 cross-process\
    \ drift).\nCollecting all 3 PRMBench shards in V831 prepares a fifth unexposed corpus (and our first multi-step mathematical/logical\
    \ process reasoning benchmark) for immediate zero-GPU auditing in V832.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_logits_a_9831.py\
    \ and scripts/experiments/experiment_9831_v830_fever_logits_a.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\n\
    - results/experiment_9843_v831_prmbench_cohort_authority.json\n\nTASK:\nCollect deterministic dual-pass (conditional +\
    \ unconditional) L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF logits on GPU1 (CUDA_VISIBLE_DEVICES=1) for PRMBench_Preview\
    \ Shard A (items 0:200, 200 items = 400 live teacher-forced forwards, generated_tokens=0) without ever touching evaluator_labels.json.\n\
    1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py or Exp9831-Exp9833 files):\n   - python/carnot/reporting/prmbench_logits_a_9844.py\n\
    \   - scripts/experiments/experiment_9844_v831_prmbench_logits_a.py\n   - tests/python/test_prmbench_logits_a_9844.py\n\
    2. Authenticate Exp9835 runtime retention and Exp9843 shard_a_reference by SHA256. Confirm label_access_count == 0.\n\
    3. Under exclusive GpuLease on GPU1 with Exp9774's exact env/config (gpu1_fa_fp32_nographs_nb512, GGML_CUDA_DISABLE_GRAPHS=1,\
    \ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, L_pad=512), run conditional\
    \ and unconditional forwards for all 200 Shard A items with per-item resumable checkpoints.\n4. Archive 20 deterministic\
    \ raw dual-pass .npy logit pairs (every 10th item) with SHA256 hashes, run a live bit-exact spot check verifying spot_check_max_abs_logit_error\
    \ == 0.0, and compute all Exp9843 preregistered float64 features (M_t, D_t, E_tok_t, nll_t, entropy_t, ctx deltas).\n\
    5. Record task-linked nvidia-smi gpu_telemetry, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    , and monotonic phase_timings_s. Check adversarial_verify.py --json via verifier_check (max_severity == 0, NOT raw exit\
    \ code).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of\
    \ code created or changed in this task plus every existing test importing a changed module (verified via Python AST import\
    \ inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a\
    \ time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply\
    \ budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"\
    current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read fever_logits_a_9831.py and Exp9843/Exp9774\
    \ artifacts; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/prmbench_logits_a_9844.py\
    \ and scripts/experiments/experiment_9844_v831_prmbench_logits_a.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write tests/python/test_prmbench_logits_a_9844.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n4. Acquire GPU1 lease, load frozen unsloth/Qwen3.8-27B-GGUF, and process all 200 Shard\
    \ A items (400 forwards), printing a flushed progress line before/after model load and every 20 items (~25s heartbeat)\
    \ plus before/after spot check.\n5. Run all owned gating checks (pytest 100.0 percent statement coverage, ruff, format,\
    \ mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json verifier_check max_severity==0,\
    \ verdict_row_consistency_lint --strict), then the post-gate health_run, and publish results/experiment_9844_v831_prmbench_logits_a.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9844), task_id (\"exp9844-prmbench-logits-a\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_qwen38_27b_prmbench_shard_a\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum, methodology,\
    \ runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry, concurrent_model_count (1), runner_selection (\"\
    single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v831_prmbench_logits_a or complete_disqualified_v831_prmbench_logits_a.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- prmbench_logits_a_ready_score: integer 0/1.\n\
    - item_count (200), forward_count (400), raw_pair_archive_count (20), spot_check_max_abs_logit_error (0.0), label_access_count\
    \ (0), features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9844_v831_prmbench_logits_a.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9845-prmbench-logits-b
  title: 'Exp9845: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9843 PRMBench_Preview Shard
    B (items 200:400, 400 GPU1 forwards, 20 raw .npy pairs, profiled telemetry)'
  phase: 4
  track: data_collection
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9845_v831_prmbench_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9835-contract
  - exp9843-prmbench-cohort-authority
  gated_on:
  - upstream: exp9835-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9843-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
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
  prompt: "CONTEXT:\nExp9843 sealed 600 completely unexposed unique-question step-level reasoning items from hitsmy/PRMBench_Preview\
    \ (<=512 tokens, 3 shards of 200 items each, evaluator_labels.json strictly unopened). Exp9835 retained Exp9774's qualified\
    \ deterministic GPU1 runtime (gpu1_fa_fp32_nographs_nb512, flash_attn=True, L_pad=512, 0/200 glitches, 0.0 cross-process\
    \ drift).\nCollecting all 3 PRMBench shards in V831 prepares a fifth unexposed corpus (and our first multi-step mathematical/logical\
    \ process reasoning benchmark) for immediate zero-GPU auditing in V832.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_logits_b_9832.py\
    \ and scripts/experiments/experiment_9832_v830_fever_logits_b.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\n\
    - results/experiment_9843_v831_prmbench_cohort_authority.json\n\nTASK:\nCollect deterministic dual-pass (conditional +\
    \ unconditional) L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF logits on GPU1 (CUDA_VISIBLE_DEVICES=1) for PRMBench_Preview\
    \ Shard B (items 200:400, 200 items = 400 live teacher-forced forwards, generated_tokens=0) without ever touching evaluator_labels.json.\n\
    1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py or Exp9831-Exp9833 files):\n   - python/carnot/reporting/prmbench_logits_b_9845.py\n\
    \   - scripts/experiments/experiment_9845_v831_prmbench_logits_b.py\n   - tests/python/test_prmbench_logits_b_9845.py\n\
    2. Authenticate Exp9835 runtime retention and Exp9843 shard_b_reference by SHA256. Confirm label_access_count == 0.\n\
    3. Under exclusive GpuLease on GPU1 with Exp9774's exact env/config (gpu1_fa_fp32_nographs_nb512, GGML_CUDA_DISABLE_GRAPHS=1,\
    \ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, L_pad=512), run conditional\
    \ and unconditional forwards for all 200 Shard B items with per-item resumable checkpoints.\n4. Archive 20 deterministic\
    \ raw dual-pass .npy logit pairs (every 10th item) with SHA256 hashes, run a live bit-exact spot check verifying spot_check_max_abs_logit_error\
    \ == 0.0, and compute all Exp9843 preregistered float64 features (M_t, D_t, E_tok_t, nll_t, entropy_t, ctx deltas).\n\
    5. Record task-linked nvidia-smi gpu_telemetry, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    , and monotonic phase_timings_s. Check adversarial_verify.py --json via verifier_check (max_severity == 0, NOT raw exit\
    \ code).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of\
    \ code created or changed in this task plus every existing test importing a changed module (verified via Python AST import\
    \ inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a\
    \ time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply\
    \ budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"\
    current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read fever_logits_b_9832.py and Exp9843/Exp9774\
    \ artifacts; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/prmbench_logits_b_9845.py\
    \ and scripts/experiments/experiment_9845_v831_prmbench_logits_b.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write tests/python/test_prmbench_logits_b_9845.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n4. Acquire GPU1 lease, load frozen unsloth/Qwen3.8-27B-GGUF, and process all 200 Shard\
    \ B items (400 forwards), printing a flushed progress line before/after model load and every 20 items (~25s heartbeat)\
    \ plus before/after spot check.\n5. Run all owned gating checks (pytest 100.0 percent statement coverage, ruff, format,\
    \ mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json verifier_check max_severity==0,\
    \ verdict_row_consistency_lint --strict), then the post-gate health_run, and publish results/experiment_9845_v831_prmbench_logits_b.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9845), task_id (\"exp9845-prmbench-logits-b\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_qwen38_27b_prmbench_shard_b\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum, methodology,\
    \ runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry, concurrent_model_count (1), runner_selection (\"\
    single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v831_prmbench_logits_b or complete_disqualified_v831_prmbench_logits_b.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- prmbench_logits_b_ready_score: integer 0/1.\n\
    - item_count (200), forward_count (400), raw_pair_archive_count (20), spot_check_max_abs_logit_error (0.0), label_access_count\
    \ (0), features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9845_v831_prmbench_logits_b.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9846-prmbench-logits-c
  title: 'Exp9846: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9843 PRMBench_Preview Shard
    C (items 400:600, 400 GPU1 forwards, 20 raw .npy pairs, profiled telemetry)'
  phase: 4
  track: data_collection
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9846_v831_prmbench_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9835-contract
  - exp9843-prmbench-cohort-authority
  gated_on:
  - upstream: exp9835-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9843-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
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
  prompt: "CONTEXT:\nExp9843 sealed 600 completely unexposed unique-question step-level reasoning items from hitsmy/PRMBench_Preview\
    \ (<=512 tokens, 3 shards of 200 items each, evaluator_labels.json strictly unopened). Exp9835 retained Exp9774's qualified\
    \ deterministic GPU1 runtime (gpu1_fa_fp32_nographs_nb512, flash_attn=True, L_pad=512, 0/200 glitches, 0.0 cross-process\
    \ drift).\nCollecting all 3 PRMBench shards in V831 prepares a fifth unexposed corpus (and our first multi-step mathematical/logical\
    \ process reasoning benchmark) for immediate zero-GPU auditing in V832.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_logits_c_9833.py\
    \ and scripts/experiments/experiment_9833_v830_fever_logits_c.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\n\
    - results/experiment_9843_v831_prmbench_cohort_authority.json\n\nTASK:\nCollect deterministic dual-pass (conditional +\
    \ unconditional) L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF logits on GPU1 (CUDA_VISIBLE_DEVICES=1) for PRMBench_Preview\
    \ Shard C (items 400:600, 200 items = 400 live teacher-forced forwards, generated_tokens=0) without ever touching evaluator_labels.json.\n\
    1. Create ONLY new V831-owned files (do NOT modify historical_contract_inputs.py or Exp9831-Exp9833 files):\n   - python/carnot/reporting/prmbench_logits_c_9846.py\n\
    \   - scripts/experiments/experiment_9846_v831_prmbench_logits_c.py\n   - tests/python/test_prmbench_logits_c_9846.py\n\
    2. Authenticate Exp9835 runtime retention and Exp9843 shard_c_reference by SHA256. Confirm label_access_count == 0.\n\
    3. Under exclusive GpuLease on GPU1 with Exp9774's exact env/config (gpu1_fa_fp32_nographs_nb512, GGML_CUDA_DISABLE_GRAPHS=1,\
    \ GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, L_pad=512), run conditional\
    \ and unconditional forwards for all 200 Shard C items with per-item resumable checkpoints.\n4. Archive 20 deterministic\
    \ raw dual-pass .npy logit pairs (every 10th item) with SHA256 hashes, run a live bit-exact spot check verifying spot_check_max_abs_logit_error\
    \ == 0.0, and compute all Exp9843 preregistered float64 features (M_t, D_t, E_tok_t, nll_t, entropy_t, ctx deltas).\n\
    5. Record task-linked nvidia-smi gpu_telemetry, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    , and monotonic phase_timings_s. Check adversarial_verify.py --json via verifier_check (max_severity == 0, NOT raw exit\
    \ code).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of\
    \ code created or changed in this task plus every existing test importing a changed module (verified via Python AST import\
    \ inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a\
    \ time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply\
    \ budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"\
    current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read fever_logits_c_9833.py and Exp9843/Exp9774\
    \ artifacts; emit a flushed progress line before and after reading.\n2. Write python/carnot/reporting/prmbench_logits_c_9846.py\
    \ and scripts/experiments/experiment_9846_v831_prmbench_logits_c.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write tests/python/test_prmbench_logits_c_9846.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n4. Acquire GPU1 lease, load frozen unsloth/Qwen3.8-27B-GGUF, and process all 200 Shard\
    \ C items (400 forwards), printing a flushed progress line before/after model load and every 20 items (~25s heartbeat)\
    \ plus before/after spot check.\n5. Run all owned gating checks (pytest 100.0 percent statement coverage, ruff, format,\
    \ mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json verifier_check max_severity==0,\
    \ verdict_row_consistency_lint --strict), then the post-gate health_run, and publish results/experiment_9846_v831_prmbench_logits_c.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9846), task_id (\"exp9846-prmbench-logits-c\"\
    ), milestone (\"2026.12.831\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_qwen38_27b_prmbench_shard_c\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF\
    \ Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum, methodology,\
    \ runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry, concurrent_model_count (1), runner_selection (\"\
    single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v831_prmbench_logits_c or complete_disqualified_v831_prmbench_logits_c.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- prmbench_logits_c_ready_score: integer 0/1.\n\
    - item_count (200), forward_count (400), raw_pair_archive_count (20), spot_check_max_abs_logit_error (0.0), label_access_count\
    \ (0), features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9846_v831_prmbench_logits_c.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
- id: exp9847-capstone
  title: 'Exp9847: Unconditionally reconcile all 13 V831 outcomes (Exp9835-Exp9847), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V830 lineage read-only, explicitly assert milestone==2026.12.831, and freeze honest continuation
    boundaries for V832 under current_milestone_only_v1'
  phase: 4
  track: reconciliation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.831
  deliverable: results/experiment_9847_v831_capstone.json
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
  prompt: "CONTEXT:\nExp9847 is the unconditional capstone reconciliation for milestone 2026.12.831 (Exp9835-Exp9847, 13 tasks\
    \ across 4 phases).\nIt MUST run regardless of whether individual upstream experiments passed, returned honest nulls,\
    \ or blocked, and MUST NEVER declare verdict_class=\"partial\" for external upstream nulls or blocks.\n\nEXISTING CODE\
    \ TO READ FIRST:\n- python/carnot/reporting/v830_capstone.py and scripts/experiments/experiment_9834_v830_capstone.py\
    \ (READ-ONLY)\n- openspec/change-proposals/v830-capstone-inputs.json (sha256:573f5975217943f838b7722f076883e5823577ee4b5baaac6ea3484a9e44f969)\n\
    - python/carnot/reporting/historical_contract_inputs.py (READ-ONLY — DO NOT MODIFY THIS FILE)\n- results/experiment_9835_v831_contract.json\
    \ through results/experiment_9846_v831_prmbench_logits_c.json\n\nTASK:\nUnconditionally reconcile all 13 V831 outcomes\
    \ (Exp9835-Exp9847), recompute stable G1-G4 via scripts/publication_gate.py --json, preserve V789-V830 lineage read-only\
    \ with rollover-safe preserved-archive lookup, explicitly assert milestone == \"2026.12.831\", offload bulky tables to\
    \ hashed sidecars (<10 MB primary JSON), and freeze honest continuation boundaries for V832.\n1. CRITICAL NON-MUTATION\
    \ RULE: Do NOT modify historical_contract_inputs.py or any pre-existing shared module. Create ONLY new V831-owned files:\n\
    \   - python/carnot/reporting/v831_capstone.py\n   - scripts/experiments/experiment_9847_v831_capstone.py\n   - openspec/change-proposals/v831-capstone-inputs.json\n\
    \   - tests/python/test_v831_capstone_9847.py\n2. Reconcile all 13 tasks (Exp9835-Exp9847) directly from on-disk artifacts\
    \ with SHA256 verification:\n   - Phase 1: Exp9835 contract, Exp9836 FEVER admission, Exp9837 Victris v32.\n   - Phase\
    \ 2: Exp9838 FEVER prospective static/3-source transfer + Pure-CAL150 FST-CP/SAFER/SCoRE/SCRC, Exp9839 FEVER shifted self-learning\
    \ (qa->fever STREAM450), Exp9840 sealed FEVER TEST300 audit (GAP-ORACLE-DISTINCT, Pure-CAL150 FST-CP alpha=0.1, transfer,\
    \ shifted self-learning).\n   - Phase 3: Exp9841 FEVER native service cost + GPU telemetry + external hardware leads,\
    \ Exp9842 TAUTOLOGY-clean pure-Rust FEVER parity.\n   - Phase 4: Exp9843 PRMBench_Preview cohort authority (600 unique-question\
    \ reasoning steps), Exp9844-Exp9846 PRMBench Shards A/B/C, Exp9847 capstone.\n3. Run scripts/publication_gate.py --json\
    \ live and record exact G1-G4 booleans and unmet_gates (never emit deprecated publication_blocker_count).\n4. Freeze explicit\
    \ continuation_decisions for V832: preserve every honest scientific null without retrying as a win; record whether Exp9843-Exp9846\
    \ PRMBench_Preview assets are ready for direct retention and zero-GPU auditing in V832.\n5. Set verdict_class=\"positive\"\
    \ and reconciliation_ready_score=1 whenever Exp9847's own reconciliation, lineage, rollover-safe checks, coverage, cold\
    \ replay, and verifier_check pass cleanly (even if upstream science experiments returned honest nulls).\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a time-limited non-blocking health_run\
    \ (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply budget and process safety / fabrication\
    \ checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the\
    \ published artifact.\n\nCONCRETE STEPS:\n1. Read Exp9834 capstone code and all available Exp9835-Exp9846 artifacts; emit\
    \ a flushed progress line before and after reading.\n2. Create openspec/change-proposals/v831-capstone-inputs.json isolating\
    \ V789-V830 lineage; print a flushed progress line.\n3. Write python/carnot/reporting/v831_capstone.py, scripts/experiments/experiment_9847_v831_capstone.py,\
    \ and tests/python/test_v831_capstone_9847.py in chunks of <=200 lines with flushed progress messages between tool calls.\n\
    4. Run scripts/publication_gate.py --json and unconditional 13-task reconciliation, printing a flushed progress line at\
    \ each phase boundary.\n5. Run all owned gating checks (pytest 100.0 percent statement coverage, ruff, format, mypy --strict,\
    \ spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict), then the post-gate health_run, and publish results/experiment_9847_v831_capstone.json.\n- Emit a flushed\
    \ progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load,\
    \ inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever\
    \ approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between\
    \ tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s\
    \ hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check,\
    \ mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check\
    \ max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.\n\
    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.\n\
    \nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9847), task_id (\"exp9847-capstone\"), milestone (\"2026.12.831\"), run_date,\
    \ duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"no_model_load_v831_capstone\"), inference_substrate_class\
    \ (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n\
    - honest_verdict: complete_positive_v831_reconciliation or complete_disqualified_v831_reconciliation.\n- verdict_class:\
    \ positive | disqualified | blocked | null | partial.\n- reconciliation_ready_score: integer 0/1.\n- publication_gate_snapshot,\
    \ unmet_gates, current_science_paper_ready, outcome_rows, rows, per_unit_rows, fever_science_summary, shifted_learning_summary,\
    \ fever_cost_summary, fever_rust_parity_summary, prmbench_cohort_and_shards_summary, victris_summary, continuation_decisions,\
    \ historical_lineage_count, compact_table_references, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9847_v831_capstone.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
