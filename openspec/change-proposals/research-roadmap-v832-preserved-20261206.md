# Carnot Research Roadmap v832: V831 Retained Runtime & 4-Source Transfer Heads, Clean PRMBench_Preview Step-Level Reasoning Authority & 3-Shard L_pad=512 GPU1 Logits, 600-Item Admission & Sealed TEST200 Pure-CAL100 OOF-Quantile FST-CP/e-Closure/SAFER/SCoRE Audit, Shifted Self-Learning (fever->prmbench), PRMBench Native Service Cost & Pure-Rust Parity, and Victris v33

**Milestone:** 2026.12.832
**Created:** 2026-12-05 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.831, complete (`experiments_completed=10` in `results/operational_retro_2026_12_831.json`, `sha256:776185c49b4a53cce2f5982c5e5c8233b2abf3c3ec66002939151a4a422d39fa`, `60.2 min` total, zero adversarial flags). Nine tasks passed cleanly (`Exp9835` contract, `Exp9836` FEVER admission, `Exp9837` Victris `v32_exp9837` with `max_tick_ms=4.0128 <= 1000ms` and verified `LACI` citation `2611.37953`, `Exp9838` FEVER static/transfer heads `fitted_heads` `sha256:f32bbef049c95917b86ec2dd77c96732d20ef1602e764f7788b515ef0a378508`, `Exp9839` shifted self-learning `qa -> fever` with `0.0` exit-73 resume diff, `Exp9840` FEVER `TEST300` audit proving `localized_contrastive_energy` beat `legacy_raw_energy` by `+13.35pp` AUROC `CI95 [+0.0685, +0.1990]`, `combined_rich` beat `probability_length_rich` by `+0.0117` Brier `CI95 [+0.0003, +0.0227]`, `adaptive_localized_energy` beat `adaptive_probability_length_rich` by `+0.0421` Brier `CI95 [+0.0119, +0.0727]` with `0/7` accepted errors, and `adaptive_kan_tsl_refit` beat 1D legacy by `+9.12pp` AUROC while primary `GAP-ORACLE-DISTINCT` and `alpha=0.1` stayed honest null, `Exp9841` FEVER native service cost with `0.0` drift and `13.00x` Amdahl ceiling, `Exp9842` TAUTOLOGY-clean pure-Rust FEVER parity with `0` unsafe blocks and `max_abs_prob_diff_all_heads=0.0`, and `Exp9847` capstone with `milestone=2026.12.831` and G1-G4 all `true`). `Exp9843` (`PRMBench_Preview` cohort authority) passed 9 of 10 gates (`693` eligible -> `600` sealed unique-question items, `1.20s` scan, `0` overlap, vault unopened) and failed solely on `outside_checkout_cold_replay` during its 15:34 run (subsequently fixed on disk at 15:35 without republishing), pre-gate blocking `Exp9844`-`Exp9846`.
**Execution contract:** Exactly **13 tasks, Exp9848 through Exp9860**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V831 preserved queue](research-roadmap-v831-queue-preserved-20261205.yaml) (`sha256:7c41f8855589da97c2e4e65065f1f5de37ee0c56c7cfa4e7b129148f59120742`) and [V831 preserved design](research-roadmap-v831-preserved-20261205.md) (`sha256:386169a22c2256b66bd08a844440aff9aa1cd53b67cff99d64113955670d920a`) are saved byte for byte alongside `openspec/change-proposals/v831-contract-inputs.json` (`sha256:25a55ac3bd6b32ae6f677d65edb02666279402e5881aafddad304477f110662b`), `openspec/change-proposals/v831-capstone-inputs.json` (`sha256:9f13c1526ae103ac8ffdb221bc22e6f1c70a5e6dbfb00a8212960389cdde9565`), `results/operational_retro_2026_12_831.json` (`sha256:776185c49b4a53cce2f5982c5e5c8233b2abf3c3ec66002939151a4a422d39fa`), and all 13 V831 artifacts (`Exp9835`-`Exp9847`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V831 proved and why V832 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V831 Contract (`Exp9835`) & Capstone (`Exp9847`) | **BOTH PASSED (`contract_ready_score=1`, `reconciliation_ready_score=1`, zero flags):** read-only `historical_contract_inputs.py`, AST importer checks, eight-asset retention, exact `milestone=2026.12.831`, and G1-G4 all `true`. | Does not qualify V832's 13-task contract or retain `Exp9838`'s passed FEVER heads alongside QA, dialogue, and general heads. |
| `FEVER Gold Evidence` Static, Transfer & Certification (`Exp9836`, `Exp9838`, `Exp9840`) | **CONTEXTUAL CONTRAST & BRIER WINS + EXACT FST-CP CLIFF DIAGNOSIS (`fever_audit_complete_score=1`):** `localized_contrastive_energy` (`0.7477`) beat `legacy_raw_energy` (`0.6143`) by `+13.35pp` AUROC (`CI95 [+0.0685, +0.1990]`); `combined_rich` (`0.7733` / `0.1946`) beat `probability_length_rich` (`0.7449` / `0.2062`) by `+0.0117` Brier (`CI95 [+0.0003, +0.0227]`). | Standalone `localized_contrastive_energy` vs `probability_length_rich` stayed honest null (`+0.28pp`). `Pure-CAL150 FST-CP` halted at `tau=0.01` because `accepted_count=0` at `0.01`. V832 `Exp9855`/`Exp9857` fix this with **TRAIN300-OOF-Quantile FST-CP (`2609.37493` / `CARE` `2606.08969`) + Bai & Ramdas e-Closure Recertification (`2610.35821`)**. |
| `FEVER` Shifted Self-Learning (`Exp9839` -> `Exp9840`) | **CROSS-CORPUS BRIER WIN + 1D STALL CURE REPLICATED (`fever_online_predictions_ready_score=1`):** `adaptive_localized_energy` (`0.6838` AUROC / `0.2413` Brier, `0/7` accepted errors) beat `adaptive_probability_length_rich` (`0.6617` / `0.2834`, `17/53` errors) by `+0.0421` Brier (`CI95 [+0.0119, +0.0727]`); `adaptive_kan_tsl_refit` beat 1D legacy by `+9.12pp` AUROC (`CI95 [+0.0063, +0.1775]`) and `+0.0971` Brier. | AUROC delta (`+2.21pp`) stayed honest null. V832 `Exp9856` tests stronger domain shift (`FEVER Gold -> PRMBench_Preview` math/logic steps) with `e-Closure`/`CAEA`/`CARE`/`MIG` shadows. |
| FEVER Native Service Cost (`Exp9841`) & Pure-Rust Parity (`Exp9842`) | **BOTH PASSED CLEANLY (`service_cost_ready_score=1`, `fever_rust_parity_ready_score=1`, zero flags):** `0.0` 3-process drift, `100%` native parity, `13.00x` Amdahl ceiling, `0` unsafe Rust blocks, `max_abs_prob_diff_all_heads=0.0`, `11.49x` descriptive batch speedup. | Covers FEVER only. V832 `Exp9858`-`Exp9859` extend native service cost (with full retro-requested phase spans and GPU telemetry) and TAUTOLOGY-clean pure-Rust parity (including `OOF-Quantile FST-CP` + `e-Closure`) to `PRMBench_Preview`. |
| `PRMBench_Preview` Authority & Shards (`Exp9843`-`Exp9846`) | `Exp9843` passed 9 of 10 gates (`693` eligible -> `600` unique-question items across 8 reasoning error categories, `1.20s` scan, `0` overlap) and failed only on `outside_checkout_cold_replay` during its 15:34 run; `Exp9844`-`Exp9846` pre-gate blocked cleanly (zero wasted GPU time). | V832 `Exp9849` qualifies `PRMBench_Preview` authority cleanly with passing in-run cold replay, unblocking all 3 GPU1 shards (`Exp9851`-`Exp9853`) and closing the entire `PRMBench_Preview` verification, self-learning, cost, and Rust parity arc in one milestone. |
| Victris `v32_exp9837` (`Exp9837`) | **PASSED OFFLINE (`victris_v32_ready_score=1`, `verdict_class=null`, `max_tick_ms=4.0128 <= 1000ms`):** qualified `LACI`/`COP`/`Retrospective-OCP` across 32 generations and caught `LACI` citation correction (`2611.37953`). | Offline only (`arena-sim` absent); does not yet include `e-Closure` (`2610.35821`), `CAEA` (`2605.06788`), or `CARE`/`CRT` (`2606.08969`/`2510.08748`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`) + Zero-Leakage `OOF-Quantile FST-CP` & `e-Closure` on Multi-Step Mathematical/Logical Reasoning (`hitsmy/PRMBench_Preview`):** Carnot has audited QA, dialogue, general text, and Wikipedia claims, but has not yet executed an unexposed step-level math/logic reasoning audit. `Exp9849` closes `Exp9843`'s single cold-replay defect cleanly; `Exp9851`-`Exp9854` collect and admit all 600 dual-pass `L_pad=512` items (`1,200` live GPU1 forwards, `60` raw `.npy` pairs, `diff<=1e-12`, zero label access); `Exp9855` seals 13 prospective arms (8 PRMBench + 5 zero-shot 4-source transfer heads) and replaces V831's empty-set `0.01` grid cliff with **Zero-Leakage Pure-`CAL100` `TRAIN300`-OOF-Quantile `FST-CP` (`2609.37493` / `CARE` `2606.08969`) + Bai & Ramdas `e-Closure` (`2610.35821`)**; and `Exp9857` opens `TEST200` once (`N=200`, 10,000 draws, `seed=9849`) across all 8 reasoning error categories.
2. **FR-06 / FR-11: Cross-Domain Continuous Self-Learning (`FEVER Gold -> PRMBench_Preview`) and Victris `v33_exp9850`:** `Exp9850` advances Victris to `v33_exp9850` with **e-Closure Recertification (`2610.35821`)**, **Conformal Agent Error Attribution (`CAEA`, `2605.06788`)**, **`CARE`/`CRT` OOF-Quantile Fixed-Sequence Control (`2606.08969`/`2510.08748`)**, verified `LACI` citation (`2611.37953`), and 33-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9856` runs causal delayed-block continuous self-learning across a major domain shift (`V831 FEVER Gold prior -> PRMBench STREAM300`, 15 blocks of 20) with full-vector `adaptive_kan_tsl_refit`, real E2E-020 exit-73 crash recovery (`0.0` diff), and non-interfering V832 (`e-Closure`/`CAEA`/`CARE`/`MIG` `2602.01034`) + V831-V825 shadows.
3. **FR-05 / FR-08 / NFR-01 / NFR-02: Native `flash_attn=True` PRMBench Complete-Service Cost, Telemetry Instrumentation, and TAUTOLOGY-Clean Pure-Rust Parity:** `Exp9858` measures complete-service cost across 3 fresh GPU1 processes on 100 sealed `PRMBench_Preview` `TEST200` items (`0.0` drift, `100%` native parity, full `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and explicit disjoint phase spans closing V831 retro's instrumentation actions) plus 2026 external hardware/solver leads. `Exp9859` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9859.rs`, `<=1e-12` across all 600 items, including `OOF-Quantile FST-CP` + `e-Closure` + 4-source transfer). `Exp9860` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.832"`).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V832. Generator weights stay frozen.

## Research recorded before experiment design

The V832 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-05 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Recertifying decisions via e-closure* — Bai & Ramdas ([`arXiv:2610.35821`](https://arxiv.org/abs/2610.35821), Oct 2026) | Active controller in `Exp9850` (`v33_exp9850`), Pure-`CAL100` recertification lane in `Exp9855`/`Exp9857`/`Exp9859`, online shadow in `Exp9856`, overhead slice in `Exp9858` | Strictly `CAL100`-sealed after 5-fold OOF `TRAIN300` selection; never touches `TEST200` |
| *Conformal Agent Error Attribution (`CAEA`)* ([`arXiv:2605.06788`](https://arxiv.org/abs/2605.06788), NeurIPS 2026) & *CARE* ([`arXiv:2606.08969`](https://arxiv.org/abs/2606.08969)) / *CRT* ([`arXiv:2510.08748`](https://arxiv.org/abs/2510.08748)) | Active controllers in `Exp9850`, motivates `TRAIN300`-OOF-Quantile `FST-CP` in `Exp9849`/`Exp9855`/`Exp9857`/`Exp9859`, non-interfering shadows in `Exp9856`, overhead in `Exp9858` | External 1000 ms reply gate only in `Exp9850`; never alters sealed `Exp9849` primary gates |
| *Stepwise Intrinsic Rewards (`MIG`)* ([`arXiv:2602.01034`](https://arxiv.org/abs/2602.01034)), *HSRM* ([`arXiv:2608.30841`](https://arxiv.org/abs/2608.30841)), *PRISM* (`2603.02479`, `2606.09078`), *uPRM* (`2605.10158`), & *ScalePRM* (`2512.03244`) | Diagnostic token-shift features in `Exp9851`-`Exp9854`, shadow in `Exp9856`, 8-category PRMBench analysis & deferred reference leads in `Exp9857`-`Exp9858` | Frozen GGUF generator weights unchanged; zero hidden-state weight training |
| *FPGA KAN Spline-Locality Online Learning* (`2602.02056`, ICML '26), *KANELÉ* (`2512.12850`), *FPGA-ASIC Ising Co-Design* (`2602.15985`, ICCAD '26), *Anechoic* (`2610.13368`), *CN101* (`2608.00754`), *EnerGNN* (`2610.33930`), Extropic `Z1`/`THRML`/`Thermalizers`, Logical Intelligence `Kona`/`Aleph`, `frankenjax`, `jax-rs`, `kani` | External hardware and solver operation-mapping leads in `Exp9858` and pure-Rust parity context in `Exp9859` | External leads only; zero local FPGA, ASIC, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained V826-V831 assets: Exp9774 L_pad=512 GPU1 runtime, Exp9838 FEVER heads, Exp9825 QA heads, Exp9812 dialogue heads, Exp9799 general heads, Exp9847 V831 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Pure-CAL100 OOF-Quantile FST-CP + 2610.35821 e-Closure + Read-Only historical_contract_inputs.py + TAUTOLOGY-Clean Rust"]
  C["Exp9848: V832 13-task contract, V780-V831 isolation, retain 5 upstream assets"]
  A["Exp9849: Clean PRMBench_Preview cohort authority (600 unique-question items, 8 error categories, <=512 tokens, passing in-run cold replay)"]
  V["Exp9850: Victris v33 e-Closure (2610.35821), CAEA (2605.06788), CARE/CRT (2606.08969/2510.08748), LACI (2611.37953), 33-Gen Conformal Elo"]
  SA["Exp9851: PRMBench Shard A (0:200, 400 GPU1 forwards, 20 raw pairs, GPU telemetry)"]
  SB["Exp9852: PRMBench Shard B (200:400, 400 GPU1 forwards, 20 raw pairs, GPU telemetry)"]
  SC["Exp9853: PRMBench Shard C (400:600, 400 GPU1 forwards, 20 raw pairs, GPU telemetry)"]
  M["Exp9854: Clean 600-item PRMBench admission + 60-pair float64 cold recompute (diff<=1e-12) + zero label access"]
  S["Exp9855: PRMBench prospective static & 4-source transfer heads (13 arms) + Pure-CAL100 OOF-Quantile FST-CP + e-Closure / SAFER / SCoRE / SCRC"]
  L["Exp9856: Cross-domain shifted FR-11 self-learning (V831 FEVER prior -> PRMBench STREAM300, adaptive_kan_tsl_refit) + E2E-020 exit-73 + V832-V825 shadows"]
  E["Exp9857: One-shot sealed PRMBench TEST200 audit (N=200, 10k bootstrap, seed=9849, GAP-ORACLE-DISTINCT + OOF-Quantile FST-CP/e-Closure + 8 error categories)"]
  K["Exp9858: Native flash_attn=True L_pad=512 PRMBench complete-service cost (3 GPU1 procs, 0.0 drift, 100% parity, GPU telemetry & phase spans) + external HW map"]
  R["Exp9859: TAUTOLOGY-clean zero-unsafe pure-Rust PRMBench linear + KAN-TSL + 4-source transfer + OOF-Quantile FST-CP/e-Closure/SAFER/SCoRE/SCRC scorer (<=1e-12 parity on 600 items)"]
  Z["Exp9860: Unconditional 13-outcome V832 capstone reconciliation (assert milestone==2026.12.832) preserving V789-V831 lineage"]
  P --> C
  O --> C
  C --> A
  C --> SA
  C --> SB
  C --> SC
  A --> SA
  A --> SB
  A --> SC
  A --> M
  SA --> M
  SB --> M
  SC --> M
  M --> S --> E
  M --> L --> E
  C -. "static & 4-source transfer head authorities" .-> S
  C -. "online & FEVER-head authorities" .-> L
  C --> K
  S --> K
  L --> K
  M --> R
  S --> R
  E --> Z
  K --> Z
  R --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp9849` seals `PRMBench_Preview` `TRAIN300/CAL100/TEST200` roles before label derivation, `Exp9851`-`Exp9856`, `Exp9858`, and `Exp9859` keep `TEST200` labels strictly unopened, and `Exp9857` opens `TEST200` labels once after authenticating `Exp9855` and `Exp9856` seals. All four GPU tasks (`Exp9851`-`Exp9853`, `Exp9858`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V832 Contract (Retaining 5 Passed Upstream Assets), Clean `PRMBench_Preview` Authority, and Victris v33 (Exp9848–Exp9850)

`Exp9848` qualifies the 13-task V832 (`2026.12.832`) contract, isolates V780-V831 data-driven in `v832-contract-inputs.json` without modifying `historical_contract_inputs.py`, and directly retains `Exp9774` runtime, `Exp9838` FEVER heads, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads, and `Exp9847` V831 lineage while keeping `Exp9843` strictly diagnostic-only.

`Exp9849` cleanly qualifies 600 unexposed unique-question `hitsmy/PRMBench_Preview` math/logic reasoning items (`<=512` tokens both arms, 8 error categories, `TRAIN300/CAL100/TEST200`, 3 balanced 200-item shards, `1.2s`-class bounded exposure scan, explicit tokenizer-metadata `target_model`, preregistered **OOF-Quantile `FST-CP` + `2610.35821` e-Closure**) with in-run passing `outside_checkout_cold_replay` (`returncode==0`), closing `Exp9843`'s sole defect.

`Exp9850` advances FR-11 continuous self-learning in Victris from `v32_exp9837` to `v33_exp9850` without modifying older Victris modules, integrating **e-Closure Recertification (`2610.35821`)**, **Conformal Agent Error Attribution (`CAEA`, `2605.06788`)**, **`CARE`/`CRT` OOF-Quantile Fixed-Sequence Control (`2606.08969`/`2510.08748`)**, verified `LACI` citation (`2611.37953`), and 33-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — Complete 3-Shard Deterministic `L_pad=512` `PRMBench_Preview` GPU1 Logits and Clean 600-Item Admission (Exp9851–Exp9854)

`Exp9851`, `Exp9852`, and `Exp9853` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three `PRMBench_Preview` shards (`0:200`, `200:400`, `400:600`; 400 live GPU1 forwards and 20 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, full `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and disjoint monotonic phase spans).

`Exp9854` admits all 600 `PRMBench_Preview` dual-pass items across Shards A/B/C, cold-recomputes all 60 archived raw `.npy` pairs in float64 (`max_abs_recompute_diff <= 1e-12`), enforces `label_access_count=0`, verifies Stepwise `MIG` (`2602.01034`) feature schemas, and publishes hashed static (`TRAIN300/CAL100/TEST200`) and online (`STREAM300` = 15 blocks of 20) views.

## Phase 3 — PRMBench Prospective Static & 4-Source Transfer Heads (Pure-`CAL100` OOF-Quantile `FST-CP` + `e-Closure`), Cross-Domain Shifted Self-Learning (`FEVER -> PRMBench`), and Sealed `TEST200` Audit (Exp9855–Exp9857)

`Exp9855` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `PRMBench_Preview` `TRAIN300/CAL100`, sealing 8 PRMBench-trained arms and 5 zero-shot 4-source transfer arms (`fever/qa/dialogue/general -> prmbench`), comparing Lane A (`SAFER`/`SCoRE`/`SCRC`) against **Lane B (Zero-Leakage Pure-`CAL100`: 5-fold OOF `TRAIN300` temperature + `TRAIN300`-OOF-Quantile `FST-CP` + `2610.35821` e-Closure Recertification)** to eliminate V831's `stopped_at=0.01` empty-set cliff.

`Exp9856` runs causal delayed-block FR-11 shifted continuous self-learning (`V831 FEVER Gold prior -> PRMBench STREAM300`, 15 blocks of 20) with local helper isolation, full-vector `adaptive_kan_tsl_refit`, real fresh-subprocess E2E-020 exit-73 crash recovery (`0.0` diff), and non-interfering V832 (`e-Closure`/`CAEA`/`CARE`/`MIG`) + V831-V825 shadows.

`Exp9857` authenticates `Exp9855` and `Exp9856` prediction seals before opening `Exp9849`'s `PRMBench_Preview` `TEST200` labels once (`N=200`, 10,000 paired bootstrap draws, `seed=9849`, `tail=0.025`), auditing `GAP-ORACLE-DISTINCT`, Pure-`CAL100` OOF-Quantile `FST-CP` + `e-Closure` (`alpha=0.1` breakthrough test), `SAFER`/`SCoRE`/`SCRC`, 4-source transfer, shifted self-learning, all 8 reasoning error categories, length-tertile slices, `2606.29054` CRC feasibility, and all 200 per-unit rows.

## Phase 4 — Native `flash_attn=True` PRMBench Complete-Service Cost, TAUTOLOGY-Clean Pure-Rust Parity, and Unconditional V832 Capstone (Exp9858–Exp9860)

`Exp9858` benchmarks 3 fresh GPU1 processes on the first 100 sealed `PRMBench_Preview` `TEST200` items (`600` live forwards, `0.0` drift, `100%` native parity, full `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, explicit disjoint phase spans), measures V832 guard and adaptation overhead, computes Amdahl ceilings, and maps 2026 external hardware/solver leads.

`Exp9859` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9859.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all 600 admitted PRMBench items across linear, KAN-TSL, 4-source transfer, and both Lane A and Lane B (`Pure-CAL100 OOF-Quantile FST-CP` + `2610.35821` e-Closure) thresholds (`<=1e-12` float64 parity, `100%` decision agreement, zero label access, single top-level `max_abs_prob_diff_all_heads` + nested `parity_breakdown`).

`Exp9860` unconditionally reconciles all 13 V832 outcomes (`Exp9848`-`Exp9860`), recomputes stable G1-G4 via `scripts/publication_gate.py --json`, preserves V789-V831 lineage read-only with rollover-safe authentication, explicitly asserts `milestone == "2026.12.832"`, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V833.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then bounded non-blocking `health_run`; 60-pair float64 recompute, 13-arm fitting + 5-fold OOF Pure-`CAL100` OOF-Quantile `FST-CP` + `e-Closure` sweep, 10,000-draw bootstrap, real E2E-020 exit-73 recovery, Rust `cargo build --release`/`test`/`clippy`, and bounded `PRMBench_Preview` cohort sealing. |
| Private disk | At least 10 GiB free for 60 fresh `PRMBench_Preview` raw dual-pass `.npy` logit pairs, hashed sidecars, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9851`-`Exp9853` PRMBench Shards A/B/C and `Exp9858` PRMBench service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`), logging `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection="single_gpu_leased_gpu1"`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9851`-`Exp9853`, `Exp9858`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9850` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2602.02056` FPGA KAN online learning, `2512.12850` KANELÉ, `2602.15985` FPGA-ASIC Ising co-design, `2610.13368` Anechoic FPGA Ising, `2608.00754` CN101 CMOS Thermodynamic AI, `2610.33930` EnerGNN, Extropic `Z1`/`THRML`/`Thermalizers`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (<=60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, emits explicit `target_model` provenance, monotonic `phase_timings_s`, and `runner_identity` (plus `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection` on GPU tasks), checks `adversarial_verify.py --json` via `verifier_check` (`max_severity==0`), and records required field `health_run`.

`Exp9848` uses Claude Opus (`max_turns=100`) for read-only contract isolation and five-asset retention. Formulaic `PRMBench_Preview` cohort sealing, PRMBench Shards A/B/C, 600-item admission, and TAUTOLOGY-clean pure-Rust scorer parity (`Exp9849`, `Exp9851`, `Exp9852`, `Exp9853`, `Exp9854`, `Exp9859`) use Codex `gpt-6.1-sol`. Victris v33, PRMBench prospective static/transfer energy, shifted self-learning, sealed PRMBench `TEST200` audit, PRMBench native service cost, and capstone reconciliation (`Exp9850`, `Exp9855`, `Exp9856`, `Exp9857`, `Exp9858`, `Exp9860`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9848`, `Exp9850`, and `Exp9860` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9848-contract | None; authenticate own inputs |
| exp9849-prmbench-cohort-authority | exp9848-contract.contract_ready_score |
| exp9850-victris-eclosure-caea-crt | None; authenticate own inputs |
| exp9851-prmbench-logits-a | exp9848-contract.v826_runtime_retained_score; exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score |
| exp9852-prmbench-logits-b | exp9848-contract.v826_runtime_retained_score; exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score |
| exp9853-prmbench-logits-c | exp9848-contract.v826_runtime_retained_score; exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score |
| exp9854-prmbench-admission | exp9849-prmbench-cohort-authority.prmbench_cohort_authority_ready_score; exp9851-prmbench-logits-a.prmbench_logits_a_ready_score; exp9852-prmbench-logits-b.prmbench_logits_b_ready_score; exp9853-prmbench-logits-c.prmbench_logits_c_ready_score |
| exp9855-prmbench-prospective-energy | exp9854-prmbench-admission.prmbench_admission_ready_score; exp9848-contract.static_methods_ready_score; exp9848-contract.v831_fever_heads_retained_score; exp9848-contract.v830_qa_heads_retained_score; exp9848-contract.v829_dialogue_heads_retained_score; exp9848-contract.v828_general_heads_retained_score |
| exp9856-prmbench-shifted-self-learning | exp9854-prmbench-admission.prmbench_admission_ready_score; exp9848-contract.online_methods_ready_score; exp9848-contract.v831_fever_heads_retained_score |
| exp9857-prmbench-decision-audit | exp9854-prmbench-admission.prmbench_admission_ready_score; exp9855-prmbench-prospective-energy.prmbench_static_predictions_ready_score; exp9856-prmbench-shifted-self-learning.prmbench_online_predictions_ready_score |
| exp9858-prmbench-complete-cost | exp9848-contract.v826_runtime_retained_score; exp9855-prmbench-prospective-energy.prmbench_static_predictions_ready_score; exp9856-prmbench-shifted-self-learning.prmbench_online_predictions_ready_score |
| exp9859-prmbench-rust-parity | exp9854-prmbench-admission.prmbench_admission_ready_score; exp9855-prmbench-prospective-energy.prmbench_static_predictions_ready_score |
| exp9860-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9848 through Exp9860, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9848-contract | results/experiment_9848_v832_contract.json |
| 2 | 1 | exp9849-prmbench-cohort-authority | results/experiment_9849_v832_prmbench_cohort_authority.json |
| 3 | 1 | exp9850-victris-eclosure-caea-crt | results/experiment_9850_v832_victris_eclosure_caea_crt.json |
| 4 | 2 | exp9851-prmbench-logits-a | results/experiment_9851_v832_prmbench_logits_a.json |
| 5 | 2 | exp9852-prmbench-logits-b | results/experiment_9852_v832_prmbench_logits_b.json |
| 6 | 2 | exp9853-prmbench-logits-c | results/experiment_9853_v832_prmbench_logits_c.json |
| 7 | 2 | exp9854-prmbench-admission | results/experiment_9854_v832_prmbench_admission.json |
| 8 | 3 | exp9855-prmbench-prospective-energy | results/experiment_9855_v832_prmbench_prospective_energy.json |
| 9 | 3 | exp9856-prmbench-shifted-self-learning | results/experiment_9856_v832_prmbench_shifted_self_learning.json |
| 10 | 3 | exp9857-prmbench-decision-audit | results/experiment_9857_v832_prmbench_decision_audit.json |
| 11 | 4 | exp9858-prmbench-complete-cost | results/experiment_9858_v832_prmbench_complete_cost.json |
| 12 | 4 | exp9859-prmbench-rust-parity | results/experiment_9859_v832_prmbench_rust_parity.json |
| 13 | 4 | exp9860-capstone | results/experiment_9860_v832_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py --strict`, `audit_roadmap_gates.py`, `canonical_url_lint.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.832
milestone_title: V831 Retained Runtime & 4-Source Transfer Heads, Clean PRMBench_Preview Step-Level Reasoning Authority &
  3-Shard L_pad=512 GPU1 Logits, 600-Item Admission & Sealed TEST200 Pure-CAL100 OOF-Quantile FST-CP/e-Closure/SAFER/SCoRE
  Audit, Shifted Self-Learning (fever->prmbench), PRMBench Native Service Cost & Pure-Rust Parity, and Victris v33
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9848-contract
  title: 'Exp9848: Qualify 13-task V832 contract with read-only historical_contract_inputs.py (V780-V831 isolation) and retain
    Exp9774 runtime plus all four passed transfer head authorities (Exp9838 FEVER, Exp9825 QA, Exp9812 dialogue, Exp9799 general)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9848_v832_contract.json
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
    addressed_by: "Exp9297 failed for two exact reasons \u2014 V791 shipped only 9 YAML tasks against a stale V790 design\
      \ doc, and direct_consumers_v788_contract timed out at 1200.06s (28 of 29 tests passed). V792 writes both matching 14-task\
      \ files together and splits direct_consumers_v788_contract into two disjoint fast node-list shards (part a and part\
      \ b) while isolating V791 into dedicated contract and victris shards (14 fast shards total)."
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
  prompt: "CONTEXT:\nV831 (2026.12.831) completed 10 executed tasks in 60.2 min with zero adversarial flags (results/operational_retro_2026_12_831.json,\
    \ sha256:776185c49b4a53cce2f5982c5e5c8233b2abf3c3ec66002939151a4a422d39fa).\nNine tasks passed cleanly (Exp9835-Exp9842\
    \ and Exp9847), Exp9843 disqualified solely on outside_checkout_cold_replay during its 15:34 run (fixed on disk at 15:35\
    \ without republishing), and Exp9844-Exp9846 pre-gate blocked cleanly.\nAll preserved and retained assets on disk:\n-\
    \ Preserved V831 design: openspec/change-proposals/research-roadmap-v831-preserved-20261205.md (sha256:386169a22c2256b66bd08a844440aff9aa1cd53b67cff99d64113955670d920a)\n\
    - Preserved V831 queue: openspec/change-proposals/research-roadmap-v831-queue-preserved-20261205.yaml (sha256:7c41f8855589da97c2e4e65065f1f5de37ee0c56c7cfa4e7b129148f59120742)\n\
    - V831 contract inputs: openspec/change-proposals/v831-contract-inputs.json (sha256:25a55ac3bd6b32ae6f677d65edb02666279402e5881aafddad304477f110662b)\n\
    - V831 capstone inputs: openspec/change-proposals/v831-capstone-inputs.json (sha256:9f13c1526ae103ac8ffdb221bc22e6f1c70a5e6dbfb00a8212960389cdde9565)\n\
    - Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9799 HaluEval/general static heads: results/experiment_9799_v828_prospective_contrastive_energy.json (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d)\n\
    - Exp9812 HaluEval/dialogue static heads: results/experiment_9812_v829_dialogue_prospective_energy.json (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711)\n\
    - Exp9825 HaluEval/qa static heads: results/experiment_9825_v830_qa_prospective_energy.json (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a)\n\
    - Exp9838 FEVER Gold Evidence static heads: results/experiment_9838_v831_fever_prospective_energy.json (sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830,\
    \ fitted_heads sha256:f32bbef049c95917b86ec2dd77c96732d20ef1602e764f7788b515ef0a378508)\n- Exp9840 FEVER TEST300 audit\
    \ (honest null on primary & alpha=0.1; localized_contrastive_energy +13.35pp AUROC over legacy_raw_energy; combined_rich\
    \ +0.0117 Brier over probability_length_rich; adaptive_localized_energy +0.0421 Brier over adaptive control; Pure-CAL150\
    \ FST-CP stopped_at=0.01 empty-set cliff diagnosed): results/experiment_9840_v831_fever_decision_audit.json (sha256:ce631ce638c176cc8d229783f371ca55e6632f01a63c6fd68c461200c5bee31e)\n\
    - Exp9841 FEVER native service cost: results/experiment_9841_v831_fever_complete_cost.json (sha256:eba64b13f05b6bbbf1a5f2f181a226a9d9e3e06960f8378f5edc6825c3ec3b45)\n\
    - Exp9842 TAUTOLOGY-clean pure-Rust FEVER parity: results/experiment_9842_v831_fever_rust_parity.json (sha256:50233cacf5166ed9c3331bc24d04ec446765db3091281ecadab59a1ab5afa3c4)\n\
    - Exp9843 PRMBench diagnostic-only cohort receipt (disqualified on cold_replay; NOT directly retained for shards): results/experiment_9843_v831_prmbench_cohort_authority.json\
    \ (sha256:1aef6594dd6bdd4f43b126e75c40136c831429683f472fc1d19d1b71680462b6)\n- Exp9847 V831 capstone: results/experiment_9847_v831_capstone.json\
    \ (sha256:5fec9db1218a88ddc58f2ac955183b479659887d6b76358e592bb2c5ec8a7d9e)\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v831_contract.py\
    \ and python/carnot/reporting/v831_contract_evidence.py (READ-ONLY)\n- scripts/experiments/experiment_9835_v831_contract.py\
    \ (READ-ONLY)\n- openspec/change-proposals/v831-contract-inputs.json (READ-ONLY)\n- python/carnot/reporting/historical_contract_inputs.py\
    \ (READ-ONLY \u2014 DO NOT MODIFY THIS FILE)\n- openspec/change-proposals/research-roadmap-vNEXT.md and research-roadmap.yaml\
    \ (active V832 contract after activation)\n\nTASK:\nQualify the 13-task V832 (2026.12.832) contract (Exp9848-Exp9860),\
    \ isolate V780-V831 lineage data-driven in openspec/change-proposals/v832-contract-inputs.json without modifying historical_contract_inputs.py\
    \ or any pre-existing shared module, and directly retain five passed upstream assets (Exp9774 runtime, Exp9838 FEVER heads,\
    \ Exp9825 QA heads, Exp9812 dialogue heads, Exp9799 general heads) plus V831 lineage (Exp9847 capstone and preserved V831\
    \ design/queue). Keep Exp9843 strictly diagnostic-only per Exp9847's continuation boundary.\n1. CRITICAL NON-MUTATION\
    \ RULE: Do NOT edit python/carnot/reporting/historical_contract_inputs.py or any pre-existing shared Python module. Create\
    \ ONLY new V832-owned files:\n   - python/carnot/reporting/v832_contract.py\n   - python/carnot/reporting/v832_contract_evidence.py\n\
    \   - scripts/experiments/experiment_9848_v832_contract.py\n   - openspec/change-proposals/v832-contract-inputs.json\n\
    \   - tests/python/test_v832_contract_9848.py\n2. Authenticate byte-exact parity between openspec/change-proposals/research-roadmap-vNEXT.md\
    \ embedded YAML and the active V832 queue (with rollover-safe preserved-archive lookup when V833 later activates), verify\
    \ exact 13-task list Exp9848-Exp9860, verify every downstream gated_on field matches an upstream REQUIRED ARTIFACT FIELD,\
    \ and assert milestone==\"2026.12.832\".\n3. Authenticate and directly retain passed upstream assets by SHA256:\n   -\
    \ Exp9774 L_pad=512 GPU1 runtime (v826_runtime_retained_score=1)\n   - Exp9838 FEVER fitted heads (v831_fever_heads_retained_score=1)\n\
    \   - Exp9825 QA fitted heads (v830_qa_heads_retained_score=1)\n   - Exp9812 dialogue fitted heads (v829_dialogue_heads_retained_score=1)\n\
    \   - Exp9799 general fitted heads (v828_general_heads_retained_score=1)\n   - V831 lineage including Exp9847 capstone\
    \ and preserved V831 design/queue (v831_lineage_retained_score=1)\n4. Verify static_methods_ready_score=1, online_methods_ready_score=1,\
    \ source_ready_score=1, and replay_authority_ready_score=1 from authenticated V831/V832 specifications.\n5. Verify historical_contract_inputs.py\
    \ is untouched via git diff / SHA256 pin and run AST-based importer inspection.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line (`print(..., flush=True)`) before and after\
    \ reading.\n2. Create openspec/change-proposals/v832-contract-inputs.json isolating V780-V831 lineage and all retained\
    \ upstream SHA256 pins; print a flushed progress line.\n3. Implement python/carnot/reporting/v832_contract_evidence.py\
    \ and python/carnot/reporting/v832_contract.py in chunks of <=200 lines with flushed progress messages between tool calls.\n\
    4. Implement scripts/experiments/experiment_9848_v832_contract.py and tests/python/test_v832_contract_9848.py in chunks\
    \ of <=200 lines with flushed progress messages between tool calls.\n5. Run all owned gating checks (pytest with 100.0\
    \ percent statement coverage, ruff check, ruff format --check, mypy --strict, spec coverage, AST importer check, cold\
    \ replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) and emit a flushed progress\
    \ line before and after each check.\n6. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9848_v832_contract.json,\
    \ and print a final flushed summary line.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement\
    \ coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout\
    \ cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9848), task_id\
    \ (\"exp9848-contract\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v832_contract\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v832_contract\
    \ or complete_disqualified_v832_contract.\n- verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score:\
    \ integer 0/1.\n- v826_runtime_retained_score: integer 0/1.\n- v828_general_heads_retained_score: integer 0/1.\n- v829_dialogue_heads_retained_score:\
    \ integer 0/1.\n- v830_qa_heads_retained_score: integer 0/1.\n- v831_fever_heads_retained_score: integer 0/1.\n- v831_lineage_retained_score:\
    \ integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score: integer 0/1.\n- online_methods_ready_score:\
    \ integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- historical_contract_inputs_unmodified (true), preserved_v831_reference,\
    \ retained_exp9774_reference, retained_exp9799_reference, retained_exp9812_reference, retained_exp9825_reference, retained_exp9838_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9848_v832_contract.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9849-prmbench-cohort-authority
  title: 'Exp9849: Cleanly qualify 600 unexposed unique-question hitsmy/PRMBench_Preview step-level reasoning items (<=512
    tokens both arms, 8 error types, TRAIN300/CAL100/TEST200, OOF-Quantile FST-CP + 2610.35821 e-Closure preregistered, passing
    in-run cold replay)'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9849_v832_prmbench_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9848-contract
  gated_on:
  - upstream: exp9848-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9843-prmbench-cohort-authority
    verdict: complete_disqualified_v831_prmbench_cohort_authority
    addressed_by: In V831, Exp9843 (results/experiment_9843_v831_prmbench_cohort_authority.json, sha256:1aef6594dd6bdd4f43b126e75c40136c831429683f472fc1d19d1b71680462b6)
      passed 9 of 10 gates (including 100 percent coverage, 1.20s bounded exposure scan, 693 eligible -> 600 sealed unique-question
      items across 8 error categories, max_total_tokens=512, zero overlap, vault unopened). It failed solely on outside_checkout_cold_replay
      (returncode=1, 0.216s, empty stdout) during its 15:34 run before an on-disk fix at 15:35 passed cold replay (returncode=0)
      without republishing. Exp9849 writes fresh V832-owned PRMBench authority modules with self-contained sys.path/cwd isolation
      for outside-checkout cold replay, verifies cold replay passes inside the published invocation before publishing, records
      diagnostic cross-check against Exp9843's public roster without inheriting Exp9843's disqualified verdict, and preregisters
      OOF-Quantile FST-CP (2609.37493 / CARE 2606.08969) plus e-closure recertification (2610.35821) to close V831 Exp9838's
      stopped_at=0.01 empty-set cliff.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV831 Exp9843 (sha256:1aef6594dd6bdd4f43b126e75c40136c831429683f472fc1d19d1b71680462b6) confirmed that\
    \ cached hitsmy/PRMBench_Preview (sha256:3efe79ff688751369da6161635c247318611032071ee46cde6a20a95125bc966) yields 693\
    \ eligible unique-question math/logic reasoning items (<=512 Qwen3.8-27B tokens on BOTH correct and error arms) across\
    \ 8 error categories (circular, confidence, counterfactual, deception, domain_inconsistency, missing_condition, redundency,\
    \ step_contradiction) with 0 overlap against all prior corpora in 1.20s.\nExp9843 disqualified solely because outside_checkout_cold_replay\
    \ returned exit code 1 in 0.216s during its 15:34 published run (a subsequent 15:35 fix passed cold replay with returncode\
    \ 0 on disk, never republished).\nV831 Exp9838/Exp9840 also diagnosed why Pure-CAL150 FST-CP certified 0 items on FEVER:\
    \ ascending fixed probability cuts [0.01, 0.02, ..., 1.00] stopped at tau=0.01 where accepted_count=0. Anchoring the fixed\
    \ sequence strictly at TRAIN300 5-fold OOF empirical score quantiles (q in [0.10, 0.15, ..., 0.90], zero CAL100 access)\
    \ keeps exact finite-sample FWER <= delta (zero Bonferroni penalty) while guaranteeing non-empty CAL100 support at step\
    \ 1, and Bai & Ramdas e-closure recertification (arXiv:2610.35821) uniformly tightens certificate slack.\n\nEXISTING CODE\
    \ TO READ FIRST:\n- python/carnot/reporting/prmbench_cohort_authority_9843.py (READ-ONLY diagnostic reference)\n- scripts/experiments/experiment_9843_v831_prmbench_cohort_authority.py\
    \ (READ-ONLY diagnostic reference)\n- python/carnot/reporting/fever_gold_cohort_authority_9830.py (READ-ONLY passed reference)\n\
    - results/experiment_9848_v832_contract.json (authenticate contract_ready_score==1)\n\nTASK:\nCreate V832-owned PRMBench_Preview\
    \ cohort authority files (without modifying any Exp9843 or older module) and seal 600 completely unexposed unique-question\
    \ reasoning-step items (300 correct, 300 error, TRAIN300 / CAL100 / TEST200, 3 balanced 200-item shards A/B/C) with strictly\
    \ unopened evaluator labels and passing in-run outside-checkout cold replay.\n1. Create ONLY new V832-owned files:\n \
    \  - openspec/capabilities/prmbench-cohort-authority-9849/spec.md\n   - python/carnot/reporting/prmbench_cohort_authority_9849.py\n\
    \   - scripts/experiments/experiment_9849_v832_prmbench_cohort_authority.py\n   - tests/python/test_prmbench_cohort_authority_9849.py\n\
    2. Authenticate hitsmy/PRMBench_Preview (sha256:3efe79ff688751369da6161635c247318611032071ee46cde6a20a95125bc966) and\
    \ embedded Qwen3.8-27B GGUF tokenizer metadata (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,\
    \ vocab_only=True, n_gpu_layers=0, inference_invoked=false, inference_weights_loaded=false, generated_tokens=0).\n3. Run\
    \ bounded corpus-only exposure scan against prior cohorts (never scanning arbitrary results/ JSONs), verify source_id_overlap_count==0\
    \ and prose_shingle_overlap_count==0, verify max_total_tokens<=512 on both arms, and seal TRAIN300/CAL100/TEST200 and\
    \ shards A/B/C (200 items each) BEFORE deriving evaluator_labels.json (0444 read-only vault, evaluator_labels_unopened=true,\
    \ roles_sealed_before_label_access=true).\n4. Preregister inside protocol.json:\n   - Paired bootstrap protocol on TEST200\
    \ (N=200, 10,000 shared draws, seed=9849, tail=0.025).\n   - Dual-pass localized contrastive energy formulas (M_t, D_t,\
    \ E_tok_t, entropy_t, ctx conditional minus unconditional, plus Stepwise Marginal Information Gain 2602.01034 diagnostic).\n\
    \   - Lane A: CAL100 temperature + accept_lte=0.1/reject_gte=0.9 + SAFER Clopper-Pearson + SCoRE e-value + SCRC Hoeffding.\n\
    \   - Lane B (Zero-Leakage Pure-CAL100): 5-fold OOF TRAIN300 temperature + TRAIN300-OOF-Quantile FST-CP (q in [0.10, 0.15,\
    \ 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90], zero CAL100 leakage, arXiv:2609.37493 / CARE arXiv:2606.08969)\
    \ + e-Closure Recertification (arXiv:2610.35821) at alpha in [0.1, 0.2, 0.4].\n   - 4-source zero-shot transfer plan (V831\
    \ FEVER, V830 QA, V829 dialogue, V828 general -> PRMBench) and FEVER -> PRMBench shifted self-learning plan.\n5. CRITICAL\
    \ COLD-REPLAY FIX: Make outside_checkout_cold_replay run cleanly from /tmp using absolute paths and self-contained sys.path\
    \ setup, assert returncode==0 inside the published invocation, and record diagnostic roster parity against Exp9843's public_roster.json\
    \ (without relying on Exp9843's disqualified status).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates\
    \ and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-cohort-authority-9849/spec.md\
    \ and implement python/carnot/reporting/prmbench_cohort_authority_9849.py in chunks of <=200 lines with flushed progress\
    \ messages between tool calls.\n3. Implement scripts/experiments/experiment_9849_v832_prmbench_cohort_authority.py and\
    \ tests/python/test_prmbench_cohort_authority_9849.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n4. Execute the runner so it builds the fresh V832 seal, executes outside_checkout_cold_replay from /tmp\
    \ (asserting returncode==0), runs all owned gating checks (100.0 percent statement coverage, ruff, ruff format, mypy --strict,\
    \ spec coverage, AST importer check, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict),\
    \ and prints flushed progress lines before and after every step.\n5. Run bounded non-blocking health_run (affects_gate=false),\
    \ publish results/experiment_9849_v832_prmbench_cohort_authority.json, and verify prmbench_cohort_authority_ready_score==1.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9849), task_id (\"exp9849-prmbench-cohort-authority\"\
    ), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v832_prmbench_authority\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (dict with hf_id \"unsloth/Qwen3.8-27B-GGUF\", role \"gguf_tokenizer_metadata_only\", inference_invoked false, inference_weights_loaded\
    \ false, reference), generated_tokens (0), verifier_is_oracle (false), random_seed (9849), reproducibility_checksum, methodology,\
    \ runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v832_prmbench_cohort_authority\
    \ or complete_disqualified_v832_prmbench_cohort_authority.\n- verdict_class: positive | disqualified | blocked | null\
    \ | partial.\n- prmbench_cohort_authority_ready_score: integer 0/1.\n- eligible_candidate_count, role_counts (TRAIN300/CAL100/TEST200),\
    \ category_counts (all 8 categories), max_total_tokens (<=512), source_id_overlap_count (0), prose_shingle_overlap_count\
    \ (0), exposure_scan_wall_time_s, roles_sealed_before_label_access (true), evaluator_labels_unopened (true), seal_reference,\
    \ public_roster_reference, shard_a_reference, shard_b_reference, shard_c_reference, evaluator_labels_reference, preregistered_protocol,\
    \ diagnostic_exp9843_roster_comparison, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9849_v832_prmbench_cohort_authority.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9850-victris-eclosure-caea-crt
  title: 'Exp9850: Advance Victris continuous self-learning (FR-11) to v33_exp9850 with e-Closure Recertification (2610.35821),
    Conformal Agent Error Attribution (CAEA, 2605.06788), CARE/CRT OOF-Quantile Fixed-Sequence Control (2606.08969 / 2510.08748),
    verified LACI citation (2611.37953), and 33-Gen Conformal Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9850_v832_victris_eclosure_caea_crt.json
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
  prompt: "CONTEXT:\nV831 Exp9837 (sha256:38f144a48aee39daf00dbeb110fcb80dc26409f487358b2c1fbab1fac80697d4) qualified Victris\
    \ v32_exp9837 cleanly offline (victris_v32_ready_score=1, verdict_class=null, max_tick_ms=4.0128 <= 1000ms external budget,\
    \ 32-generation Conformal Elo) and mechanically caught that Locally Adaptive Conformal Inference (LACI) is arXiv:2611.37953\
    \ (not 2611.36016).\nV832 literature research identified three high-leverage 2026 conformal self-learning advances:\n\
    1. e-Closure Conformal Recertification (Bai & Ramdas, arXiv:2610.35821, Oct 2026): exploits computable validity-certificate\
    \ slack via state-indexed e-closure to uniformly tighten CRC and e-BH decisions.\n2. Conformal Agent Error Attribution\
    \ (CAEA, Feng et al., arXiv:2605.06788, NeurIPS 2026): finite-sample conformal step-error attribution across sequential\
    \ agent trajectories for decisive error isolation and targeted rollback.\n3. CARE / Conformal Risk Training (Bedi et al.,\
    \ arXiv:2606.08969; CRT, arXiv:2510.08748, NeurIPS 2026): OOF-quantile fixed-sequence safety control and end-to-end risk-calibrated\
    \ decision training.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/laci_cop_retro_9837.py (or the Exp9837 Victris\
    \ module; READ-ONLY)\n- scripts/experiments/experiment_9837_v831_victris_laci_cop_retro.py (READ-ONLY)\n- results/experiment_9837_v831_victris_laci_cop_retro.json\
    \ (READ-ONLY)\n\nTASK:\nAdvance FR-11 continuous self-learning in Victris from v32_exp9837 to v33_exp9850 without modifying\
    \ any older Victris module or weakening any assertion.\n1. Create ONLY new V832-owned files:\n   - openspec/capabilities/victris-eclosure-caea-crt-9850/spec.md\n\
    \   - python/carnot/victris/eclosure_caea_crt_9850.py\n   - scripts/experiments/experiment_9850_v832_victris_eclosure_caea_crt.py\n\
    \   - tests/python/test_victris_eclosure_caea_crt_9850.py\n2. Implement and mathematically verify:\n   - State-indexed\
    \ e-closure recertification over CRC/e-BH validity slack (arXiv:2610.35821), checking finite-sample validity preservation\
    \ and strict slack recovery.\n   - Conformal Agent Error Attribution (CAEA, arXiv:2605.06788) sequential decisive-step\
    \ error isolator over synthetic multi-step trajectories with rollback verification.\n   - CARE / CRT OOF-quantile fixed-sequence\
    \ risk controller (arXiv:2606.08969 / arXiv:2510.08748) confirming zero empty-set cliff and exact FWER <= delta.\n   -\
    \ Verified LACI citation provenance (arXiv:2611.37953) correcting V831's 2611.36016 mismatch cleanly.\n   - 33-generation\
    \ Conformal Elo across v1_exp9258 through v33_exp9850.\n3. Gate timing ONLY on the external Victris 1000 ms reply budget\
    \ (max_tick_ms <= 1000.0). Never assert tighter internal latency thresholds.\n4. Keep honest offline framing when arena-sim\
    \ is absent (arena_sim_installed=false, arena_strength_established=false, heldout_matches_played=0, verdict_class=\"null\"\
    , victris_v33_ready_score=1).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend\
    \ ONLY on checks of code created or changed in this task plus every existing test importing a changed module (verified\
    \ via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER\
    \ gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external\
    \ Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n\
    - Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE\
    \ TO READ FIRST files and emit a flushed progress line before and after reading.\n2. Write openspec/capabilities/victris-eclosure-caea-crt-9850/spec.md\
    \ and python/carnot/victris/eclosure_caea_crt_9850.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9850_v832_victris_eclosure_caea_crt.py and tests/python/test_victris_eclosure_caea_crt_9850.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run all owned gating checks (100.0 percent\
    \ statement coverage, ruff, ruff format, mypy --strict, spec coverage, AST importer check, outside-checkout cold replay,\
    \ adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run bounded non-blocking health_run (affects_gate=false), publish results/experiment_9850_v832_victris_eclosure_caea_crt.json,\
    \ and emit a final flushed summary line.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement\
    \ coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout\
    \ cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9850), task_id\
    \ (\"exp9850-victris-eclosure-caea-crt\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_victris_v33\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_null_victris_v33_eclosure_caea_crt\
    \ or complete_positive_victris_v33_eclosure_caea_crt or complete_disqualified_victris_v33_eclosure_caea_crt.\n- verdict_class:\
    \ null | positive | disqualified | blocked | partial.\n- victris_v33_ready_score: integer 0/1.\n- external_1000ms_budget_passed\
    \ (true), max_tick_ms, arena_sim_installed, arena_strength_established, heldout_matches_played, generations_evaluated\
    \ (33), archive_versions, eclosure_summary_2610_35821, caea_summary_2605_06788, care_crt_summary, laci_verified_citation\
    \ (\"2611.37953\"), conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9850_v832_victris_eclosure_caea_crt.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9851-prmbench-logits-a
  title: 'Exp9851: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9849 PRMBench_Preview Shard
    A (items 0:200, 400 GPU1 forwards, 20 raw .npy pairs, full GPU telemetry & phase spans)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9851_v832_prmbench_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: &id001
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quant: Q4_K_M
    architecture: qwen35
    role: frozen_teacher_forced_logits_only
    generated_tokens: 0
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9848-contract
  - exp9849-prmbench-cohort-authority
  gated_on:
  - upstream: exp9848-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9849-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9844-prmbench-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V831, exp9844-prmbench-logits-a (sha256:7ca5ae0f4defb19e6adedfc97958fade8df3bdc27ae8b226d5680e431ce43fd1)
      pre-gate blocked because upstream Exp9843 disqualified solely on outside_checkout_cold_replay. V832 Exp9849 cleanly
      qualifies PRMBench_Preview cohort authority with in-run passing cold replay, unblocking Shard A on retained Exp9774
      gpu1_fa_fp32_nographs_nb512 runtime.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV832 Exp9848 retained Exp9774's qualified L_pad=512 GPU1 runtime (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7,\
    \ gpu1_fa_fp32_nographs_nb512, 0/200 canary glitches, 0.0 cross-process drift).\nV832 Exp9849 cleanly sealed 600 unexposed\
    \ hitsmy/PRMBench_Preview unique-question step-level reasoning items (<=512 tokens both arms, evaluator_labels.json strictly\
    \ unopened) split into three balanced 200-item shards.\nIn V831, exp9844-prmbench-logits-a pre-gate blocked solely because\
    \ Exp9843 failed cold replay; Exp9849 fixes that gate cleanly.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_logits_a_exp9831.py\
    \ (or equivalent Expexp9831 passed FEVER shard module; READ-ONLY)\n- scripts/experiments/experiment_exp9831_v830_fever_logits_a.py\
    \ (READ-ONLY)\n- results/experiment_9848_v832_contract.json and results/experiment_9849_v832_prmbench_cohort_authority.json\n\
    \nTASK:\nCollect deterministic dual-pass L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) logits for Exp9849 PRMBench_Preview\
    \ Shard A (items 0:200, 200 items = 400 live teacher-forced GPU1 forwards, generated_tokens=0, 20 raw dual-pass .npy logit\
    \ pairs archived for float64 cold recompute, spot_check_max_abs_logit_error==0.0, label_access_count==0).\n1. Create ONLY\
    \ new V832-owned files:\n   - openspec/capabilities/prmbench-logits-a-9851/spec.md\n   - python/carnot/reporting/prmbench_logits_a_9851.py\n\
    \   - scripts/experiments/experiment_9851_v832_prmbench_logits_a.py\n   - tests/python/test_prmbench_logits_a_9851.py\n\
    2. Authenticate Exp9848 retained Exp9774 runtime and Exp9849 shard_a.json by SHA256. Never open evaluator_labels.json\
    \ (assert label_access_count==0 and vault read-only mtime/sha256 unchanged).\n3. Acquire exclusive GPU1 lease (CUDA_VISIBLE_DEVICES=1,\
    \ concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\") using Exp9774's exact gpu1_fa_fp32_nographs_nb512\
    \ env/kwargs. Log real nvidia-smi gpu_telemetry before load, during forwards, and after unload, plus disjoint monotonic\
    \ phase_timings_s (launch, model_load, compute, spot_check, owned_gates, publication) to satisfy V831 retro telemetry\
    \ actions.\n4. For each of the 200 items, run conditional (problem + prior steps + candidate step) and unconditional (candidate\
    \ step only) padded L_pad=512 teacher-forced forward passes, compute all float64 localized contrastive energy and probability/length\
    \ features plus Stepwise Marginal Information Gain (MIG, arXiv:2602.01034) token-shift statistics, checkpoint per item,\
    \ archive 20 raw dual-pass .npy pairs with SHA256 hashes, and verify spot_check_max_abs_logit_error==0.0 on repeated forwards.\n\
    5. Keep generated_tokens=0 and inference_substrate_class=\"model_load_no_generation\".\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-logits-a-9851/spec.md\
    \ and python/carnot/reporting/prmbench_logits_a_9851.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9851_v832_prmbench_logits_a.py and tests/python/test_prmbench_logits_a_9851.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests (mocked/fixture-safe),\
    \ ruff, ruff format, mypy --strict, and spec coverage; print flushed progress lines before and after each check.\n5. Execute\
    \ the live GPU1 collection for Shard A (200 items, 400 forwards), printing a flushed progress line before model load,\
    \ after model load, every 10 items inside the loop (<=60s cadence), and after spot-checks.\n6. Run cold replay, adversarial_verify\
    \ --json (verifier_check max_severity==0), verdict_row_consistency_lint --strict, and bounded non-blocking health_run\
    \ (affects_gate=false), then publish results/experiment_9851_v832_prmbench_logits_a.json.\n- Emit a flushed progress line\
    \ (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference,\
    \ subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches\
    \ 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n\
    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run\
    \ owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,\
    \ scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),\
    \ and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited\
    \ post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9851), task_id (\"exp9851-prmbench-logits-a\"), milestone (\"2026.12.832\"), run_date, duration_s,\
    \ gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"live_gpu_qwen38_27b_prmbench_shard_a\"), inference_substrate_class\
    \ (\"model_load_no_generation\"), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry,\
    \ concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v832_prmbench_logits_a\
    \ or complete_disqualified_v832_prmbench_logits_a.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - prmbench_logits_a_ready_score: integer 0/1.\n- item_count (200), forward_count (400), raw_pair_count (20), spot_check_max_abs_logit_error\
    \ (0.0), label_access_count (0), shard_features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9851_v832_prmbench_logits_a.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9852-prmbench-logits-b
  title: 'Exp9852: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9849 PRMBench_Preview Shard
    B (items 200:400, 400 GPU1 forwards, 20 raw .npy pairs, full GPU telemetry & phase spans)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9852_v832_prmbench_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9848-contract
  - exp9849-prmbench-cohort-authority
  gated_on:
  - upstream: exp9848-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9849-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9845-prmbench-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V831, exp9845-prmbench-logits-b (sha256:ba9d79d59a23ef085d3531f71a998ea5ea268bc76369fa60e279174104294507)
      pre-gate blocked because upstream Exp9843 disqualified solely on outside_checkout_cold_replay. V832 Exp9849 cleanly
      qualifies PRMBench_Preview cohort authority with in-run passing cold replay, unblocking Shard B on retained Exp9774
      gpu1_fa_fp32_nographs_nb512 runtime.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV832 Exp9848 retained Exp9774's qualified L_pad=512 GPU1 runtime (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7,\
    \ gpu1_fa_fp32_nographs_nb512, 0/200 canary glitches, 0.0 cross-process drift).\nV832 Exp9849 cleanly sealed 600 unexposed\
    \ hitsmy/PRMBench_Preview unique-question step-level reasoning items (<=512 tokens both arms, evaluator_labels.json strictly\
    \ unopened) split into three balanced 200-item shards.\nIn V831, exp9845-prmbench-logits-b pre-gate blocked solely because\
    \ Exp9843 failed cold replay; Exp9849 fixes that gate cleanly.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_logits_b_exp9832.py\
    \ (or equivalent Expexp9832 passed FEVER shard module; READ-ONLY)\n- scripts/experiments/experiment_exp9832_v830_fever_logits_b.py\
    \ (READ-ONLY)\n- results/experiment_9848_v832_contract.json and results/experiment_9849_v832_prmbench_cohort_authority.json\n\
    \nTASK:\nCollect deterministic dual-pass L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) logits for Exp9849 PRMBench_Preview\
    \ Shard B (items 200:400, 200 items = 400 live teacher-forced GPU1 forwards, generated_tokens=0, 20 raw dual-pass .npy\
    \ logit pairs archived for float64 cold recompute, spot_check_max_abs_logit_error==0.0, label_access_count==0).\n1. Create\
    \ ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-logits-b-9852/spec.md\n   - python/carnot/reporting/prmbench_logits_b_9852.py\n\
    \   - scripts/experiments/experiment_9852_v832_prmbench_logits_b.py\n   - tests/python/test_prmbench_logits_b_9852.py\n\
    2. Authenticate Exp9848 retained Exp9774 runtime and Exp9849 shard_b.json by SHA256. Never open evaluator_labels.json\
    \ (assert label_access_count==0 and vault read-only mtime/sha256 unchanged).\n3. Acquire exclusive GPU1 lease (CUDA_VISIBLE_DEVICES=1,\
    \ concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\") using Exp9774's exact gpu1_fa_fp32_nographs_nb512\
    \ env/kwargs. Log real nvidia-smi gpu_telemetry before load, during forwards, and after unload, plus disjoint monotonic\
    \ phase_timings_s (launch, model_load, compute, spot_check, owned_gates, publication) to satisfy V831 retro telemetry\
    \ actions.\n4. For each of the 200 items, run conditional (problem + prior steps + candidate step) and unconditional (candidate\
    \ step only) padded L_pad=512 teacher-forced forward passes, compute all float64 localized contrastive energy and probability/length\
    \ features plus Stepwise Marginal Information Gain (MIG, arXiv:2602.01034) token-shift statistics, checkpoint per item,\
    \ archive 20 raw dual-pass .npy pairs with SHA256 hashes, and verify spot_check_max_abs_logit_error==0.0 on repeated forwards.\n\
    5. Keep generated_tokens=0 and inference_substrate_class=\"model_load_no_generation\".\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-logits-b-9852/spec.md\
    \ and python/carnot/reporting/prmbench_logits_b_9852.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9852_v832_prmbench_logits_b.py and tests/python/test_prmbench_logits_b_9852.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests (mocked/fixture-safe),\
    \ ruff, ruff format, mypy --strict, and spec coverage; print flushed progress lines before and after each check.\n5. Execute\
    \ the live GPU1 collection for Shard B (200 items, 400 forwards), printing a flushed progress line before model load,\
    \ after model load, every 10 items inside the loop (<=60s cadence), and after spot-checks.\n6. Run cold replay, adversarial_verify\
    \ --json (verifier_check max_severity==0), verdict_row_consistency_lint --strict, and bounded non-blocking health_run\
    \ (affects_gate=false), then publish results/experiment_9852_v832_prmbench_logits_b.json.\n- Emit a flushed progress line\
    \ (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference,\
    \ subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches\
    \ 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n\
    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run\
    \ owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,\
    \ scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),\
    \ and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited\
    \ post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9852), task_id (\"exp9852-prmbench-logits-b\"), milestone (\"2026.12.832\"), run_date, duration_s,\
    \ gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"live_gpu_qwen38_27b_prmbench_shard_b\"), inference_substrate_class\
    \ (\"model_load_no_generation\"), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry,\
    \ concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v832_prmbench_logits_b\
    \ or complete_disqualified_v832_prmbench_logits_b.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - prmbench_logits_b_ready_score: integer 0/1.\n- item_count (200), forward_count (400), raw_pair_count (20), spot_check_max_abs_logit_error\
    \ (0.0), label_access_count (0), shard_features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9852_v832_prmbench_logits_b.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9853-prmbench-logits-c
  title: 'Exp9853: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9849 PRMBench_Preview Shard
    C (items 400:600, 400 GPU1 forwards, 20 raw .npy pairs, full GPU telemetry & phase spans)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9853_v832_prmbench_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9848-contract
  - exp9849-prmbench-cohort-authority
  gated_on:
  - upstream: exp9848-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9849-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9846-prmbench-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V831, exp9846-prmbench-logits-c (sha256:9fe1f90751f38cde0ff2d02527a1a2c1f7339ce1b1397c734283569f52fa42d4)
      pre-gate blocked because upstream Exp9843 disqualified solely on outside_checkout_cold_replay. V832 Exp9849 cleanly
      qualifies PRMBench_Preview cohort authority with in-run passing cold replay, unblocking Shard C on retained Exp9774
      gpu1_fa_fp32_nographs_nb512 runtime.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV832 Exp9848 retained Exp9774's qualified L_pad=512 GPU1 runtime (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7,\
    \ gpu1_fa_fp32_nographs_nb512, 0/200 canary glitches, 0.0 cross-process drift).\nV832 Exp9849 cleanly sealed 600 unexposed\
    \ hitsmy/PRMBench_Preview unique-question step-level reasoning items (<=512 tokens both arms, evaluator_labels.json strictly\
    \ unopened) split into three balanced 200-item shards.\nIn V831, exp9846-prmbench-logits-c pre-gate blocked solely because\
    \ Exp9843 failed cold replay; Exp9849 fixes that gate cleanly.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_logits_c_exp9833.py\
    \ (or equivalent Expexp9833 passed FEVER shard module; READ-ONLY)\n- scripts/experiments/experiment_exp9833_v830_fever_logits_c.py\
    \ (READ-ONLY)\n- results/experiment_9848_v832_contract.json and results/experiment_9849_v832_prmbench_cohort_authority.json\n\
    \nTASK:\nCollect deterministic dual-pass L_pad=512 frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M) logits for Exp9849 PRMBench_Preview\
    \ Shard C (items 400:600, 200 items = 400 live teacher-forced GPU1 forwards, generated_tokens=0, 20 raw dual-pass .npy\
    \ logit pairs archived for float64 cold recompute, spot_check_max_abs_logit_error==0.0, label_access_count==0).\n1. Create\
    \ ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-logits-c-9853/spec.md\n   - python/carnot/reporting/prmbench_logits_c_9853.py\n\
    \   - scripts/experiments/experiment_9853_v832_prmbench_logits_c.py\n   - tests/python/test_prmbench_logits_c_9853.py\n\
    2. Authenticate Exp9848 retained Exp9774 runtime and Exp9849 shard_c.json by SHA256. Never open evaluator_labels.json\
    \ (assert label_access_count==0 and vault read-only mtime/sha256 unchanged).\n3. Acquire exclusive GPU1 lease (CUDA_VISIBLE_DEVICES=1,\
    \ concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\") using Exp9774's exact gpu1_fa_fp32_nographs_nb512\
    \ env/kwargs. Log real nvidia-smi gpu_telemetry before load, during forwards, and after unload, plus disjoint monotonic\
    \ phase_timings_s (launch, model_load, compute, spot_check, owned_gates, publication) to satisfy V831 retro telemetry\
    \ actions.\n4. For each of the 200 items, run conditional (problem + prior steps + candidate step) and unconditional (candidate\
    \ step only) padded L_pad=512 teacher-forced forward passes, compute all float64 localized contrastive energy and probability/length\
    \ features plus Stepwise Marginal Information Gain (MIG, arXiv:2602.01034) token-shift statistics, checkpoint per item,\
    \ archive 20 raw dual-pass .npy pairs with SHA256 hashes, and verify spot_check_max_abs_logit_error==0.0 on repeated forwards.\n\
    5. Keep generated_tokens=0 and inference_substrate_class=\"model_load_no_generation\".\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-logits-c-9853/spec.md\
    \ and python/carnot/reporting/prmbench_logits_c_9853.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9853_v832_prmbench_logits_c.py and tests/python/test_prmbench_logits_c_9853.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests (mocked/fixture-safe),\
    \ ruff, ruff format, mypy --strict, and spec coverage; print flushed progress lines before and after each check.\n5. Execute\
    \ the live GPU1 collection for Shard C (200 items, 400 forwards), printing a flushed progress line before model load,\
    \ after model load, every 10 items inside the loop (<=60s cadence), and after spot-checks.\n6. Run cold replay, adversarial_verify\
    \ --json (verifier_check max_severity==0), verdict_row_consistency_lint --strict, and bounded non-blocking health_run\
    \ (affects_gate=false), then publish results/experiment_9853_v832_prmbench_logits_c.json.\n- Emit a flushed progress line\
    \ (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference,\
    \ subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches\
    \ 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n\
    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run\
    \ owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,\
    \ scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),\
    \ and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited\
    \ post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT\
    \ FIELDS:\n- experiment_id (9853), task_id (\"exp9853-prmbench-logits-c\"), milestone (\"2026.12.832\"), run_date, duration_s,\
    \ gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"live_gpu_qwen38_27b_prmbench_shard_c\"), inference_substrate_class\
    \ (\"model_load_no_generation\"), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry,\
    \ concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v832_prmbench_logits_c\
    \ or complete_disqualified_v832_prmbench_logits_c.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - prmbench_logits_c_ready_score: integer 0/1.\n- item_count (200), forward_count (400), raw_pair_count (20), spot_check_max_abs_logit_error\
    \ (0.0), label_access_count (0), shard_features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9853_v832_prmbench_logits_c.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9854-prmbench-admission
  title: 'Exp9854: Admit all 600 unexposed PRMBench_Preview dual-pass step-level reasoning items from Shards A/B/C (Exp9851+Exp9852+Exp9853),
    cold-recompute 60 raw logit pairs (diff<=1e-12), and publish unified static and online views without opening labels'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9854_v832_prmbench_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9849-prmbench-cohort-authority
  - exp9851-prmbench-logits-a
  - exp9852-prmbench-logits-b
  - exp9853-prmbench-logits-c
  gated_on:
  - upstream: exp9849-prmbench-cohort-authority
    artifact_field: prmbench_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp9851-prmbench-logits-a
    artifact_field: prmbench_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9852-prmbench-logits-b
    artifact_field: prmbench_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9853-prmbench-logits-c
    artifact_field: prmbench_logits_c_ready_score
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
  prompt: "CONTEXT:\nV832 Exp9849 sealed 600 unexposed hitsmy/PRMBench_Preview unique-question step-level reasoning items\
    \ (TRAIN300 / CAL100 / TEST200 across 8 reasoning error categories), and Exp9851-Exp9853 collected all three deterministic\
    \ dual-pass L_pad=512 GPU1 shards (1,200 live forwards, 60 raw dual-pass .npy pairs, 0.0 spot-check error, zero label\
    \ access).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_admission_9836.py (READ-ONLY passed V831 reference)\n\
    - scripts/experiments/experiment_9836_v831_fever_admission.py (READ-ONLY)\n- results/experiment_9849_v832_prmbench_cohort_authority.json\
    \ and results/experiment_9851..9853 JSONs\n\nTASK:\nAdmit all 600 unexposed PRMBench_Preview dual-pass items across Shards\
    \ A/B/C, cold-recompute all 60 archived raw .npy logit pairs in float64 (max_abs_recompute_diff <= 1e-12), verify Stepwise\
    \ Marginal Information Gain (MIG, arXiv:2602.01034) and localized contrastive feature schemas, enforce label_access_count==0,\
    \ and publish hashed static (TRAIN300/CAL100/TEST200) and online (STREAM300 = 15 blocks of 20) feature views.\n1. Create\
    \ ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-admission-9854/spec.md\n   - python/carnot/reporting/prmbench_admission_9854.py\n\
    \   - scripts/experiments/experiment_9854_v832_prmbench_admission.py\n   - tests/python/test_prmbench_admission_9854.py\n\
    2. Authenticate Exp9849 public seal and Exp9851-Exp9853 shard manifests by SHA256. Assert 600 unique question IDs, zero\
    \ duplicates, exact TRAIN300/CAL100/TEST200 and 8-category balance, and evaluator_labels.json strictly unopened.\n3. Cold-recompute\
    \ all 60 raw dual-pass .npy pairs in float64 from disk and assert max_abs_recompute_diff <= 1e-12 across every energy,\
    \ probability, length, and MIG feature.\n4. Publish static_train_cal_test_views.json and online_stream_views.json with\
    \ SHA256 pins and emit explicit target_model=\"not_applicable_no_model_load\".\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n\
    - Gates and readiness scores depend ONLY on checks of code created or changed in this task plus every existing test importing\
    \ a changed module (verified via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide\
    \ suites run AFTER gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing\
    \ (except external Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never\
    \ a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n\
    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-admission-9854/spec.md\
    \ and python/carnot/reporting/prmbench_admission_9854.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9854_v832_prmbench_admission.py and tests/python/test_prmbench_admission_9854.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run admission + 60-pair float64 cold\
    \ recompute (printing flushed progress every 10 pairs), run all owned gating checks (100.0 percent coverage, ruff, ruff\
    \ format, mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict), and emit flushed progress lines before and after each check.\n5. Run bounded non-blocking health_run (affects_gate=false)\
    \ and publish results/experiment_9854_v832_prmbench_admission.json.\n- Emit a flushed progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess, benchmark, test\
    \ suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over\
    \ 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by\
    \ 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9854), task_id\
    \ (\"exp9854-prmbench-admission\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v832_prmbench_admission\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed,\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_positive_v832_prmbench_admission or complete_disqualified_v832_prmbench_admission.\n- verdict_class: positive\
    \ | disqualified | blocked | null | partial.\n- prmbench_admission_ready_score: integer 0/1.\n- admitted_item_count (600),\
    \ recomputed_raw_pair_count (60), max_abs_recompute_diff (<=1e-12), label_access_count (0), static_views_reference, online_views_reference,\
    \ category_counts, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,\
    \ current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9854_v832_prmbench_admission.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9855-prmbench-prospective-energy
  title: 'Exp9855: Fit and seal 13 prospective calibrated PRMBench_Preview static & 4-source transfer heads (TRAIN300/CAL100)
    with Lane A (SAFER/SCoRE/SCRC) and Lane B (Zero-Leakage Pure-CAL100 TRAIN300-OOF-Quantile FST-CP + 2610.35821 e-Closure)
    strictly before TEST200 access'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9855_v832_prmbench_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  requires:
  - exp9854-prmbench-admission
  - exp9848-contract
  gated_on:
  - upstream: exp9854-prmbench-admission
    artifact_field: prmbench_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9848-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9848-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9848-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9848-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9848-contract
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
  prompt: "CONTEXT:\nThis task fulfills CLAUDE.md \"Energy-Based Calibrated-Decision Training Floor\" on admitted PRMBench_Preview\
    \ step-level math/logic reasoning (Exp9854, TRAIN300/CAL100, TEST200 labels strictly sealed).\nV831 Exp9838/Exp9840 proved\
    \ that fixed-grid ascending FST-CP ([0.01, 0.02, ..., 1.00]) halted at tau=0.01 (accepted_count=0) when calibrated probabilities\
    \ started above 0.01.\nV832 fixes that cliff cleanly in Lane B (Zero-Leakage Pure-CAL100):\n1. Select temperature strictly\
    \ via 5-fold out-of-fold (OOF) logloss inside TRAIN300 (zero CAL100 access).\n2. Fix the ascending threshold sequence\
    \ strictly from TRAIN300 OOF empirical score quantiles (q in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60,\
    \ 0.70, 0.80, 0.90]; zero CAL100 access) and test sequentially on untouched CAL100 at full unadjusted delta=0.05 (OOF-Quantile\
    \ FST-CP, arXiv:2609.37493 / CARE arXiv:2606.08969), eliminating both Bonferroni-101 loss and empty-set early stopping!\n\
    3. Apply Bai & Ramdas e-closure recertification (arXiv:2610.35821) over state-indexed e-values on untouched CAL100 at\
    \ alpha in [0.1, 0.2, 0.4], alongside SAFER Clopper-Pearson, SCoRE e-value, and Hoeffding SCRC.\n\nEXISTING CODE TO READ\
    \ FIRST:\n- python/carnot/reporting/fever_prospective_energy_9838.py (READ-ONLY passed V831 reference)\n- scripts/experiments/experiment_9838_v831_fever_prospective_energy.py\
    \ (READ-ONLY)\n- results/experiment_9854_v832_prmbench_admission.json and retained head refs from results/experiment_9848_v832_contract.json\n\
    \nTASK:\nFit and seal 13 prospective calibrated arms strictly on PRMBench_Preview TRAIN300/CAL100 without touching TEST200\
    \ labels (assert test200_label_access_count==0).\n1. Create ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-prospective-energy-9855/spec.md\n\
    \   - python/carnot/reporting/prmbench_prospective_energy_9855.py\n   - scripts/experiments/experiment_9855_v832_prmbench_prospective_energy.py\n\
    \   - tests/python/test_prmbench_prospective_energy_9855.py\n2. Fit 8 PRMBench-trained arms on TRAIN300 using identical\
    \ L-BFGS-B regularization and standardization: localized_contrastive_energy (primary), probability_length_rich (fair matched\
    \ control), combined_rich, kan_tsl_energy, svgp_kan_energy, legacy_raw_energy, energy_donor, and prevalence.\n3. Evaluate\
    \ 5 frozen zero-shot cross-benchmark transfer arms from retained passed authorities (zero target refit):\n   - frozen_fever_localized_transfer\
    \ & frozen_fever_combined_transfer (Exp9838, sha256:f32bbef049c95917b86ec2dd77c96732d20ef1602e764f7788b515ef0a378508)\n\
    \   - frozen_qa_localized_transfer (Exp9825)\n   - frozen_dialogue_localized_transfer (Exp9812)\n   - frozen_general_localized_transfer\
    \ (Exp9799)\n4. Seal BOTH lanes on CAL100:\n   - Lane A: Exp9849 preregistered CAL100 temperature + accept_lte=0.1/reject_gte=0.9\
    \ + SAFER Clopper-Pearson + SCoRE e-value + SCRC Hoeffding + legacy grid FST-CP (diagnostic contrast).\n   - Lane B (Zero-Leakage\
    \ Pure-CAL100): 5-fold OOF TRAIN300 temperature + TRAIN300-OOF-Quantile FST-CP (q ladder fixed on TRAIN300 OOF) + Bai\
    \ & Ramdas e-Closure Recertification (arXiv:2610.35821) + Pure-CAL100 SAFER/SCoRE at alpha in [0.1, 0.2, 0.4].\n5. Seal\
    \ fitted_heads.json, full600_predictions.json, test200_predictions.json, and prediction_seal.json with SHA256 pins strictly\
    \ before TEST200 label access.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend\
    \ ONLY on checks of code created or changed in this task plus every existing test importing a changed module (verified\
    \ via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER\
    \ gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external\
    \ Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n\
    - Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-prospective-energy-9855/spec.md\
    \ and python/carnot/reporting/prmbench_prospective_energy_9855.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write scripts/experiments/experiment_9855_v832_prmbench_prospective_energy.py and tests/python/test_prmbench_prospective_energy_9855.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Fit all 13 arms, calibrate Lane A and\
    \ Lane B (OOF-Quantile FST-CP + e-closure), seal predictions (printing flushed progress per arm), run all owned gating\
    \ checks (100.0 percent coverage, ruff, ruff format, mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify\
    \ --json max_severity==0, verdict_row_consistency_lint --strict), and print progress lines before and after each check.\n\
    5. Run bounded non-blocking health_run (affects_gate=false) and publish results/experiment_9855_v832_prmbench_prospective_energy.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9855), task_id (\"exp9855-prmbench-prospective-energy\"\
    ), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v832_prmbench_static\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v832_prmbench_prospective_static\
    \ or complete_disqualified_v832_prmbench_prospective_static.\n- verdict_class: positive | disqualified | blocked | null\
    \ | partial.\n- prmbench_static_predictions_ready_score: integer 0/1.\n- test200_label_access_count (0), arm_count (13),\
    \ fitted_heads_reference, full_prediction_reference, test_prediction_reference, prediction_seal_reference, pure_cal100_oof_temperatures,\
    \ pure_cal100_oof_quantile_fst_cp_summary, pure_cal100_eclosure_summary_2610_35821, safer_clopper_pearson_cal100_summary,\
    \ score_evalue_cal100_summary, scrc_hoeffding_cal100_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9855_v832_prmbench_prospective_energy.py --date {date}. Do NOT push.\
    \ Do NOT modify scripts/research_conductor.py."
- id: exp9856-prmbench-shifted-self-learning
  title: 'Exp9856: Run cross-domain shifted FR-11 continuous self-learning (V831 FEVER Gold prior -> PRMBench_Preview STREAM300,
    15 delayed blocks of 20, adaptive_kan_tsl_refit) with real E2E-020 exit-73 recovery and e-Closure (2610.35821) + CAEA
    (2605.06788) + CARE (2606.08969) + MIG (2602.01034) shadows'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9856_v832_prmbench_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  requires:
  - exp9854-prmbench-admission
  - exp9848-contract
  gated_on:
  - upstream: exp9854-prmbench-admission
    artifact_field: prmbench_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9848-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9848-contract
    artifact_field: v831_fever_heads_retained_score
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
  prompt: "CONTEXT:\nV831 Exp9839/Exp9840 showed that under cross-corpus shift (HaluEval/qa -> FEVER), adaptive_localized_energy\
    \ beat adaptive_probability_length_rich by +0.0421 Brier (CI95 [+0.0119, +0.0727]) with 0/7 accepted errors, and full-vector\
    \ adaptive_kan_tsl_refit beat legacy 1D adaptive_kan_tsl_1d_legacy by +9.12pp AUROC (CI95 [+0.0063, +0.1775]) and +0.0971\
    \ Brier.\nExp9856 now tests an even stronger domain shift \u2014 Wikipedia fact-checking (V831 FEVER Gold prior, sha256:f32bbef049c95917b86ec2dd77c96732d20ef1602e764f7788b515ef0a378508)\
    \ to mathematical/logical step verification (PRMBench_Preview STREAM300, 15 delayed blocks of 20 items) \u2014 with strict\
    \ local helper isolation (never importing Exp9855 static modules!).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_shifted_self_learning_9839.py\
    \ (READ-ONLY passed V831 reference)\n- scripts/experiments/experiment_9839_v831_fever_shifted_self_learning.py (READ-ONLY)\n\
    - results/experiment_9854_v832_prmbench_admission.json and retained Exp9838 FEVER heads from results/experiment_9848_v832_contract.json\n\
    \nTASK:\nRun causal delayed-block FR-11 shifted continuous self-learning from V831 FEVER Gold prior across PRMBench_Preview\
    \ STREAM300 (15 delayed blocks of 20 items) with real fresh-subprocess E2E-020 exit-73 crash recovery (0.0 resume diff)\
    \ and seal final TEST200 predictions strictly before TEST200 label access (assert test200_label_access_count==0).\n1.\
    \ CRITICAL ISOLATION RULE: Do NOT import Exp9855 static modules. Own cohort validators and decision helpers locally so\
    \ both Exp9855 and Exp9856 pass zero-importer gates cleanly. Create ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-shifted-self-learning-9856/spec.md\n\
    \   - python/carnot/reporting/prmbench_shifted_self_learning_9856.py\n   - scripts/experiments/experiment_9856_v832_prmbench_shifted_self_learning.py\n\
    \   - tests/python/test_prmbench_shifted_self_learning_9856.py\n2. Run 9 online/prior arms over STREAM300 (15 causal delayed\
    \ blocks of 20, strictly causal release after prediction):\n   - adaptive_localized_energy, adaptive_probability_length_rich,\
    \ adaptive_kan_tsl_refit (full-vector refit), adaptive_kan_tsl_1d_legacy, adaptive_scale_bias, adaptive_highdim_spline,\
    \ frozen_fever_prior, frozen_fever_probability_prior, frozen_prmbench_prevalence.\n3. Run non-interfering descriptive\
    \ shadows (assert learner_state_hash_before == learner_state_hash_after):\n   - V832 shadows: e-Closure recertification\
    \ (arXiv:2610.35821), CAEA step attribution (arXiv:2605.06788), CARE OOF-quantile FST (arXiv:2606.08969), Stepwise MIG\
    \ watermark (arXiv:2602.01034).\n   - Retained V831 (using verified LACI citation 2611.37953, COP 2512.07770, Retrospective-OCP\
    \ 2511.04275, PriceCheck 2609.37493) through V825 shadows.\n4. Execute real fresh-subprocess E2E-020 exit-73 crash injection\
    \ at block 7 and verify 0.0 resume diff across all state tensors and sealed TEST200 predictions.\n\nVALIDATION GATE POLICY\
    \ (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed in this\
    \ task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a time-limited non-blocking health_run\
    \ (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply budget and process safety / fabrication\
    \ checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the\
    \ published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line\
    \ before and after reading.\n2. Write openspec/capabilities/prmbench-shifted-self-learning-9856/spec.md and python/carnot/reporting/prmbench_shifted_self_learning_9856.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write scripts/experiments/experiment_9856_v832_prmbench_shifted_self_learning.py\
    \ and tests/python/test_prmbench_shifted_self_learning_9856.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n4. Run STREAM300 delayed learning + real E2E-020 exit-73 recovery (printing flushed progress per\
    \ block), run all owned gating checks (100.0 percent coverage, ruff, ruff format, mypy --strict, spec coverage, AST importer\
    \ check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), and print flushed\
    \ progress lines before and after each check.\n5. Run bounded non-blocking health_run (affects_gate=false) and publish\
    \ results/experiment_9856_v832_prmbench_shifted_self_learning.json.\n- Emit a flushed progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess, benchmark, test\
    \ suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over\
    \ 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by\
    \ 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9856), task_id\
    \ (\"exp9856-prmbench-shifted-self-learning\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v832_prmbench_online\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed,\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_null_v832_prmbench_shifted_learning or complete_positive_v832_prmbench_shifted_learning or complete_disqualified_v832_prmbench_shifted_learning.\n\
    - verdict_class: null | positive | disqualified | blocked | partial.\n- prmbench_online_predictions_ready_score: integer\
    \ 0/1.\n- test200_label_access_count (0), completed_blocks (15), exit_73_resume_max_abs_diff (0.0), online_prediction_seal_reference,\
    \ test200_online_predictions_reference, v832_shadows_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9856_v832_prmbench_shifted_self_learning.py --date {date}. Do NOT\
    \ push. Do NOT modify scripts/research_conductor.py."
- id: exp9857-prmbench-decision-audit
  title: 'Exp9857: Authenticate Exp9855/Exp9856 seals, open Exp9849 PRMBench_Preview TEST200 labels once (N=200, 10,000 paired
    bootstrap draws, seed=9849), audit GAP-ORACLE-DISTINCT, Pure-CAL100 OOF-Quantile FST-CP + 2610.35821 e-Closure vs SAFER/SCoRE/SCRC,
    4-source transfer, shifted self-learning, and all 8 reasoning error categories'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9857_v832_prmbench_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  requires:
  - exp9854-prmbench-admission
  - exp9855-prmbench-prospective-energy
  - exp9856-prmbench-shifted-self-learning
  gated_on:
  - upstream: exp9854-prmbench-admission
    artifact_field: prmbench_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9855-prmbench-prospective-energy
    artifact_field: prmbench_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9856-prmbench-shifted-self-learning
    artifact_field: prmbench_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9840-fever-decision-audit
    verdict: complete_null_v831_fever_decision_audit
    addressed_by: In V831, Exp9840 (results/experiment_9840_v831_fever_decision_audit.json, sha256:ce631ce638c176cc8d229783f371ca55e6632f01a63c6fd68c461200c5bee31e)
      was an honest scientific null on FEVER Gold Evidence TEST300 while proving localized_contrastive_energy beat legacy_raw_energy
      by +13.35pp AUROC and adaptive_localized_energy beat adaptive control by +0.0421 Brier, and diagnosing that fixed ascending
      FST-CP halted at tau=0.01 on empty CAL150 support. Exp9857 audits a completely independent mathematical/logical step-reasoning
      cohort (PRMBench_Preview TEST200, 8 error categories) with TRAIN300-OOF-Quantile FST-CP plus Bai & Ramdas e-closure
      recertification (arXiv:2610.35821) eliminating the empty-set early stop.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp9855 sealed all 13 PRMBench_Preview static & 4-source transfer heads and both Lane A (SAFER/SCoRE/SCRC)\
    \ and Lane B (Zero-Leakage Pure-CAL100 TRAIN300-OOF-Quantile FST-CP + 2610.35821 e-Closure) certificates strictly before\
    \ TEST200 access.\nExp9856 sealed all 9 shifted self-learning arms (FEVER -> PRMBench STREAM300) strictly before TEST200\
    \ access.\nNow Exp9857 authenticates both prediction seals BEFORE opening Exp9849's PRMBench_Preview TEST200 labels ONCE\
    \ (N=200, 10,000 shared paired bootstrap draws, seed=9849, tail=0.025).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_decision_audit_9840.py\
    \ (READ-ONLY passed V831 reference)\n- scripts/experiments/experiment_9840_v831_fever_decision_audit.py (READ-ONLY)\n\
    - results/experiment_9849_v832_prmbench_cohort_authority.json, results/experiment_9855_v832_prmbench_prospective_energy.json,\
    \ results/experiment_9856_v832_prmbench_shifted_self_learning.json\n\nTASK:\nAuthenticate Exp9855 and Exp9856 prediction\
    \ seals before opening Exp9849 TEST200 labels once, compute exact paired bootstrap contrasts, audit Lane B Pure-CAL100\
    \ OOF-Quantile FST-CP + e-Closure vs Lane A SAFER/SCoRE/SCRC, audit 4-source transfer and shifted self-learning, and publish\
    \ per-error-category metrics across all 8 PRMBench reasoning error categories plus all 200 per-unit rows.\n1. Create ONLY\
    \ new V832-owned files:\n   - openspec/capabilities/prmbench-decision-audit-9857/spec.md\n   - python/carnot/reporting/prmbench_decision_audit_9857.py\n\
    \   - scripts/experiments/experiment_9857_v832_prmbench_decision_audit.py\n   - tests/python/test_prmbench_decision_audit_9857.py\n\
    2. Assert seals_authenticated_before_label_open==true and authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns,\
    \ with test200_label_open_count==1.\n3. Evaluate all 13 static/transfer arms and 9 online arms on TEST200 (10,000 paired\
    \ bootstrap draws, seed=9849):\n   - Primary GAP-ORACLE-DISTINCT contrast: localized_contrastive_energy vs probability_length_rich\
    \ (both AUROC and Brier CI95 lower > 0, accepted_count > 0, energy accepted_error <= control accepted_error -> prospective_energy_increment_score\
    \ & independent_generalization_score).\n   - Secondary contrasts: localized_contrastive_energy vs legacy_raw_energy, combined_rich\
    \ vs probability_length_rich, kan_tsl_energy / svgp_kan_energy vs linear, 4-source transfer (fever/qa/dialogue/general\
    \ -> prmbench), and online adaptive_localized_energy vs adaptive_probability_length_rich + adaptive_kan_tsl_refit vs 1D\
    \ legacy (shifted_learning_signal_score).\n   - Certification audit: Lane B Pure-CAL100 OOF-Quantile FST-CP + 2610.35821\
    \ e-Closure (pure_cal_oof_fst_eclosure_certified_alpha01_score = 1 iff at least one arm achieves non-empty alpha=0.1 certification\
    \ on Pure-CAL100 and holds on TEST200) vs SAFER Clopper-Pearson vs SCoRE e-value vs Hoeffding SCRC vs 2606.29054 CRC feasibility\
    \ diagram.\n   - Descriptive per-category slices across all 8 PRMBench error categories (circular, confidence, counterfactual,\
    \ deception, domain_inconsistency, missing_condition, redundency, step_contradiction) plus length-tertile slices and Stepwise\
    \ MIG (2602.01034) / PRISM (2603.02479, 2606.09078) / uPRM (2605.10158) / HSRM (2608.30841) deferred reference leads.\n\
    4. Report honest_verdict and verdict_class faithfully without spin (if primary CI95 crosses 0, emit honest null with prmbench_audit_complete_score=1).\n\
    \nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created\
    \ or changed in this task plus every existing test importing a changed module (verified via Python AST import inspection,\
    \ never filename regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a time-limited\
    \ non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply budget and\
    \ process safety / fabrication checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\"\
    \ in the published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress\
    \ line before and after reading.\n2. Write openspec/capabilities/prmbench-decision-audit-9857/spec.md and python/carnot/reporting/prmbench_decision_audit_9857.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write scripts/experiments/experiment_9857_v832_prmbench_decision_audit.py\
    \ and tests/python/test_prmbench_decision_audit_9857.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n4. Run the one-shot audit (printing flushed progress before seal auth, after label open, after 10k bootstrap,\
    \ and after category/certification audits), run all owned gating checks (100.0 percent coverage, ruff, ruff format, mypy\
    \ --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict), and print flushed progress lines before and after each check.\n5. Run bounded non-blocking health_run (affects_gate=false)\
    \ and publish results/experiment_9857_v832_prmbench_decision_audit.json.\n- Emit a flushed progress line (`print(...,\
    \ flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess,\
    \ benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write\
    \ any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement\
    \ by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9857), task_id\
    \ (\"exp9857-prmbench-decision-audit\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v832_prmbench_audit\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed\
    \ (9849), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n-\
    \ honest_verdict: complete_positive_v832_prmbench_decision_audit or complete_null_v832_prmbench_decision_audit or complete_disqualified_v832_prmbench_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- prmbench_audit_complete_score: integer 0/1.\n\
    - prospective_energy_increment_score: integer 0/1.\n- independent_generalization_score: integer 0/1.\n- pure_cal_oof_fst_eclosure_certified_alpha01_score:\
    \ integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- seals_authenticated_before_label_open (true), test200_label_open_count\
    \ (1), test_sample_size (200), bootstrap_draws (10000), static_arm_metrics, online_arm_metrics, paired_bootstrap_contrasts,\
    \ online_bootstrap_contrasts, pure_cal100_oof_quantile_fst_cp_test200_summary, pure_cal100_eclosure_test200_summary_2610_35821,\
    \ safer_clopper_pearson_test200_summary, score_evalue_test200_summary, scrc_test200_summary_2512_12844, cross_dataset_transfer_summary,\
    \ error_category_slices (all 8 categories), length_tertile_slices, crc_feasibility_phase_2606_29054, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9857_v832_prmbench_decision_audit.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9858-prmbench-complete-cost
  title: 'Exp9858: Benchmark native flash_attn=True L_pad=512 complete-service cost on PRMBench_Preview across 3 fresh GPU1
    processes (100 sealed TEST200 items, 0.0 drift, 100 percent native-head parity, full GPU telemetry & phase spans), measure
    V832 e-Closure/CAEA/CARE/OOF-FST overhead, and map 2026 external hardware/solver leads'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9858_v832_prmbench_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS: *id001
  model: sonnet
  agent_type: claude
  requires:
  - exp9848-contract
  - exp9855-prmbench-prospective-energy
  - exp9856-prmbench-shifted-self-learning
  gated_on:
  - upstream: exp9848-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9855-prmbench-prospective-energy
    artifact_field: prmbench_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9856-prmbench-shifted-self-learning
    artifact_field: prmbench_online_predictions_ready_score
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
  prompt: "CONTEXT:\nV831 Exp9841 (sha256:eba64b13f05b6bbbf1a5f2f181a226a9d9e3e06960f8378f5edc6825c3ec3b45) passed FEVER complete-service\
    \ cost cleanly (service_cost_ready_score=1, 0.0 3-process drift, 100 percent native parity, Amdahl LLM ceiling 13.00x,\
    \ full GPU telemetry).\nV831's operational retro (sha256:776185c49b4a53cce2f5982c5e5c8233b2abf3c3ec66002939151a4a422d39fa)\
    \ requested explicit phase spans (launch, model_load, compute, validation, publication) and GPU telemetry with concurrent_model_count\
    \ and runner_selection on every compute-bound run.\nExp9858 measures complete-service cost on PRMBench_Preview (multi-step\
    \ reasoning inputs) using Exp9774's retained GPU1 runtime and Exp9855/Exp9856 sealed heads without opening TEST200 labels.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/fever_complete_cost_9841.py (READ-ONLY passed V831 reference)\n\
    - scripts/experiments/experiment_9841_v831_fever_complete_cost.py (READ-ONLY)\n- results/experiment_9848_v832_contract.json,\
    \ results/experiment_9855_v832_prmbench_prospective_energy.json, results/experiment_9856_v832_prmbench_shifted_self_learning.json\n\
    \nTASK:\nBenchmark native flash_attn=True L_pad=512 PRMBench_Preview complete-service cost across 3 fresh GPU1 processes\
    \ on the first 100 sealed TEST200 items (600 live forwards, generated_tokens=0), measure V832 guard/adaptation overhead,\
    \ compute Amdahl ceilings, and map 2026 external hardware/solver leads.\n1. Create ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-complete-cost-9858/spec.md\n\
    \   - python/carnot/reporting/prmbench_complete_cost_9858.py\n   - scripts/experiments/experiment_9858_v832_prmbench_complete_cost.py\n\
    \   - tests/python/test_prmbench_complete_cost_9858.py\n2. Run 3 fresh isolated GPU1 processes (CUDA_VISIBLE_DEVICES=1,\
    \ exclusive GpuLease, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\") scoring the first 100 sealed\
    \ PRMBench TEST200 items with Exp9855's native fitted heads, verifying max_cross_process_prob_diff==0.0 and exact_expected_match_rate==1.0\
    \ (within 1e-6), recording real nvidia-smi gpu_telemetry and explicit disjoint phase_timings_s (launch, model_load, compute,\
    \ adaptation_guard, validation, publication).\n3. Measure Exp9856 STREAM300 adaptation and V832 guard bundle overhead\
    \ (e-Closure 2610.35821, CAEA 2605.06788, CARE OOF-Quantile FST 2606.08969, MIG 2602.01034, plus retained historical shadows)\
    \ and compute Amdahl ceilings for frozen_LLM, statistics_and_heads, and adaptation_guard_bundle.\n4. Map 2026 external\
    \ hardware & solver operation leads (evidence_class=\"external_estimate_only\", local_speedup_claim=false): 2602.02056\
    \ (ICML '26 FPGA KAN spline-locality online learning), 2512.12850 (KANEL\xC9 FPGA '26), 2602.15985 (ICCAD '26 FPGA-ASIC\
    \ Ising co-design), 2610.13368 (Anechoic FPGA Ising), 2608.00754 (CN101 CMOS Thermodynamic AI), 2610.33930 (EnerGNN),\
    \ 2608.30841 (HSRM), Extropic Z1/THRML/Thermalizers, Logical Intelligence Kona/Aleph, Dicklesworthstone/frankenjax, cryptopatrick/jax-rs,\
    \ and model-checking/kani.\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend\
    \ ONLY on checks of code created or changed in this task plus every existing test importing a changed module (verified\
    \ via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER\
    \ gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external\
    \ Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n\
    - Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Write openspec/capabilities/prmbench-complete-cost-9858/spec.md\
    \ and python/carnot/reporting/prmbench_complete_cost_9858.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9858_v832_prmbench_complete_cost.py and tests/python/test_prmbench_complete_cost_9858.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests, ruff, ruff format,\
    \ mypy --strict, and spec coverage; emit flushed progress lines before and after each check.\n5. Execute the 3 fresh GPU1\
    \ benchmark processes (printing flushed progress before and after each process and every 20 items inside each process)\
    \ plus adaptation overhead timing, then run cold replay, adversarial_verify --json (verifier_check max_severity==0), verdict_row_consistency_lint\
    \ --strict, and bounded non-blocking health_run (affects_gate=false).\n6. Publish results/experiment_9858_v832_prmbench_complete_cost.json\
    \ and print a final flushed summary line.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement\
    \ coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout\
    \ cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9858), task_id\
    \ (\"exp9858-prmbench-complete-cost\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"live_gpu_qwen38_27b_prmbench_complete_cost\"), inference_substrate_class (\"model_load_no_generation\"\
    ), MODEL_SPECS (unsloth/Qwen3.8-27B-GGUF Q4_K_M), target_model, generated_tokens (0), verifier_is_oracle (false), random_seed,\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, gpu_telemetry, concurrent_model_count\
    \ (1), runner_selection (\"single_gpu_leased_gpu1\"), health_run.\n- honest_verdict: complete_positive_v832_prmbench_complete_cost\
    \ or complete_disqualified_v832_prmbench_complete_cost.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - service_cost_ready_score: integer 0/1.\n- adaptation_cost_ready_score: integer 0/1.\n- cost_inventory_ready_score: integer\
    \ 0/1.\n- max_cross_process_prob_diff (0.0), exact_expected_match_rate (1.0), cold_model_load_timings_s, amdahl_ceiling_summary,\
    \ adaptation_guard_overhead, external_hardware_operation_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_9858_v832_prmbench_complete_cost.py --date {date}. Do NOT push. Do\
    \ NOT modify scripts/research_conductor.py."
- id: exp9859-prmbench-rust-parity
  title: 'Exp9859: Implement TAUTOLOGY-clean zero-unsafe pure-Rust PRMBench_Preview calibrated energy-head, KAN-TSL, 4-source
    transfer, Pure-CAL100 OOF-Quantile FST-CP, e-Closure (2610.35821), SAFER, SCoRE, and SCRC scorer in crates/carnot-core/src/bin/contrastive_energy_9859.rs
    proving <=1e-12 float64 parity across all 600 items'
  phase: 4
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9859_v832_prmbench_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  requires:
  - exp9854-prmbench-admission
  - exp9855-prmbench-prospective-energy
  gated_on:
  - upstream: exp9854-prmbench-admission
    artifact_field: prmbench_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9855-prmbench-prospective-energy
    artifact_field: prmbench_static_predictions_ready_score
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
  prompt: "CONTEXT:\nV831 Exp9842 (sha256:50233cacf5166ed9c3331bc24d04ec446765db3091281ecadab59a1ab5afa3c4) proved TAUTOLOGY-clean\
    \ zero-unsafe pure-Rust FEVER parity (fever_rust_parity_ready_score=1, max_abs_prob_diff_all_heads=0.0, 0 unsafe blocks,\
    \ 11.49x descriptive batch speedup) by emitting ONE top-level max_abs_prob_diff_all_heads field and nesting per-arm diffs\
    \ inside parity_breakdown.\nExp9859 extends this dual-language production parity (FR-05/FR-08/NFR-01/NFR-02) to PRMBench_Preview\
    \ step-level math/logic reasoning, including all 13 arms (linear, KAN-TSL, 4-source transfer) and both Lane A (SAFER/SCoRE/SCRC)\
    \ and Lane B (Zero-Leakage Pure-CAL100 OOF-Quantile FST-CP + 2610.35821 e-Closure) decision rules across all 600 admitted\
    \ items without opening TEST200 labels.\n\nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_9842.rs\
    \ (READ-ONLY passed V831 reference)\n- python/carnot/reporting/fever_rust_parity_9842.py (READ-ONLY)\n- scripts/experiments/experiment_9842_v831_fever_rust_parity.py\
    \ (READ-ONLY)\n- results/experiment_9854_v832_prmbench_admission.json and results/experiment_9855_v832_prmbench_prospective_energy.json\n\
    \nTASK:\nImplement zero-unsafe pure-Rust PRMBench_Preview scorer in crates/carnot-core/src/bin/contrastive_energy_9859.rs\
    \ proving <=1e-12 float64 parity and 100.0 percent decision agreement across all 600 items and all certification rules\
    \ (including Pure-CAL100 OOF-Quantile FST-CP and 2610.35821 e-Closure).\n1. Create ONLY new V832-owned files:\n   - openspec/capabilities/prmbench-rust-parity-v832-9859/spec.md\n\
    \   - crates/carnot-core/src/bin/contrastive_energy_9859.rs\n   - python/carnot/reporting/prmbench_rust_parity_9859.py\n\
    \   - scripts/experiments/experiment_9859_v832_prmbench_rust_parity.py\n   - tests/python/test_prmbench_rust_parity_9859.py\n\
    2. Enforce #![forbid(unsafe_code)] in contrastive_energy_9859.rs (rust_unsafe_blocks_count==0), pass cargo fmt --check,\
    \ cargo clippy -p carnot-core --bin contrastive_energy_9859 -- -D warnings, and cargo test -p carnot-core --bin contrastive_energy_9859.\n\
    3. Score all 600 admitted PRMBench items in both Python and compiled release Rust across all 13 arms and all decision\
    \ rules (Exp9849 p<=0.1/p>=0.9, Lane A SAFER/SCoRE/SCRC, Lane B Pure-CAL100 OOF-Quantile FST-CP and 2610.35821 e-Closure).\
    \ Assert max_abs_prob_diff_all_heads <= 1e-12, decision_agreement_rate == 1.0, and label_access_count == 0.\n4. CRITICAL\
    \ TAUTOLOGY PREVENTION: Emit ONLY ONE top-level float max_abs_prob_diff_all_heads scalar (never duplicate subset-max top-level\
    \ scalars that can collide at float64 ULP!); place every per-arm and per-split diff inside nested parity_breakdown.\n\
    5. Report descriptive rust_batch_ms and python_batch_ms (timing is descriptive only, never a gate assertion).\n\nVALIDATION\
    \ GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores depend ONLY on checks of code created or changed\
    \ in this task plus every existing test importing a changed module (verified via Python AST import inspection, never filename\
    \ regex).\n- Older milestone tests and repository-wide suites run AFTER gating checks in a time-limited non-blocking health_run\
    \ (affects_gate=false).\n- Wall-clock timing (except external Victris 1000 ms reply budget and process safety / fabrication\
    \ checks) is a reported measurement, never a gate assertion.\n- Emit gate_policy=\"current_milestone_only_v1\" in the\
    \ published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line\
    \ before and after reading.\n2. Write openspec/capabilities/prmbench-rust-parity-v832-9859/spec.md and crates/carnot-core/src/bin/contrastive_energy_9859.rs\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Build and verify Rust binary (cargo\
    \ fmt --check, cargo clippy -D warnings, cargo test, cargo build --release --bin contrastive_energy_9859) with flushed\
    \ progress lines before and after each command.\n4. Write python/carnot/reporting/prmbench_rust_parity_9859.py, scripts/experiments/experiment_9859_v832_prmbench_rust_parity.py,\
    \ and tests/python/test_prmbench_rust_parity_9859.py in chunks of <=200 lines with flushed progress messages between tool\
    \ calls.\n5. Run all owned gating checks (100.0 percent Python coverage, ruff, ruff format, mypy --strict, spec coverage,\
    \ AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) with\
    \ flushed progress lines before and after each check.\n6. Run bounded non-blocking health_run (affects_gate=false) and\
    \ publish results/experiment_9859_v832_prmbench_rust_parity.json.\n- Emit a flushed progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess, benchmark, test\
    \ suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over\
    \ 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by\
    \ 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9859), task_id\
    \ (\"exp9859-prmbench-rust-parity\"), milestone (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v832_prmbench_rust_parity\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed,\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_positive_v832_prmbench_rust_parity or complete_disqualified_v832_prmbench_rust_parity.\n- verdict_class: positive\
    \ | disqualified | blocked | null | partial.\n- prmbench_rust_parity_ready_score: integer 0/1.\n- rust_unsafe_blocks_count\
    \ (0), max_abs_prob_diff_all_heads (<=1e-12), decision_agreement_rate (1.0), label_access_count (0), parity_breakdown,\
    \ rust_batch_ms, python_batch_ms, timing_scope, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9859_v832_prmbench_rust_parity.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9860-capstone
  title: 'Exp9860: Unconditionally reconcile all 13 V832 outcomes (Exp9848-Exp9860), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V831 lineage read-only, explicitly assert milestone==2026.12.832, and freeze honest continuation
    boundaries for V833 under current_milestone_only_v1'
  phase: 4
  track: reporting
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.832
  deliverable: results/experiment_9860_v832_capstone.json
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
  prompt: "CONTEXT:\nThis capstone unconditionally reconciles all 13 V832 (2026.12.832) tasks (Exp9848-Exp9860), preserves\
    \ V789-V831 lineage read-only (building on Exp9847 sha256:5fec9db1218a88ddc58f2ac955183b479659887d6b76358e592bb2c5ec8a7d9e\
    \ and openspec/change-proposals/v831-capstone-inputs.json sha256:9f13c1526ae103ac8ffdb221bc22e6f1c70a5e6dbfb00a8212960389cdde9565),\
    \ recomputes stable publication gates G1-G4 via scripts/publication_gate.py --json, and freezes honest continuation boundaries\
    \ for V833.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v831_capstone.py (READ-ONLY passed V831 reference)\n\
    - scripts/experiments/experiment_9847_v831_capstone.py (READ-ONLY)\n- openspec/change-proposals/v831-capstone-inputs.json\
    \ (READ-ONLY)\n- results/experiment_9847_v831_capstone.json (READ-ONLY)\n- All on-disk V832 artifacts results/experiment_9848..9859*.json\n\
    \nTASK:\nUnconditionally reconcile all 13 V832 outcomes (Exp9848-Exp9860) without modifying any historical capstone or\
    \ shared module.\n1. Create ONLY new V832-owned files:\n   - openspec/change-proposals/v832-capstone-inputs.json\n   -\
    \ python/carnot/reporting/v832_capstone.py\n   - scripts/experiments/experiment_9860_v832_capstone.py\n   - tests/python/test_v832_capstone_9860.py\n\
    2. Authenticate all 12 upstream V832 artifacts (Exp9848-Exp9859) by SHA256, classify every disposition faithfully (passed,\
    \ null, blocked, disqualified, missing), and NEVER promote a null, blocked, or disqualified task into a positive scientific\
    \ win.\n3. Explicitly assert milestone == \"2026.12.832\" (preventing stale milestone rot), preserve V789-V831 lineage\
    \ read-only with rollover-safe preserved-archive lookup, recompute live G1-G4 via scripts/publication_gate.py --json (reporting\
    \ unmet_gates, never deprecated publication_blocker_count), offload bulky tables to hashed sidecars so primary JSON stays\
    \ strictly <10 MB, and freeze explicit V833 continuation boundaries (including recommending the next independent reasoning/code\
    \ corpus such as cached TAUR-Lab/MuSR or google/simpleqa-verified or live-GPU repair verification if PRMBench closes cleanly).\n\
    4. Remember CLAUDE.md verdict_class rule: if any upstream V832 tasks were externally blocked, record them faithfully in\
    \ outcome_rows while keeping this capstone's own reconciliation verdict terminal (never emit verdict_class=\"partial\"\
    \ for external upstream blocks).\n\nVALIDATION GATE POLICY (current_milestone_only_v1):\n- Gates and readiness scores\
    \ depend ONLY on checks of code created or changed in this task plus every existing test importing a changed module (verified\
    \ via Python AST import inspection, never filename regex).\n- Older milestone tests and repository-wide suites run AFTER\
    \ gating checks in a time-limited non-blocking health_run (affects_gate=false).\n- Wall-clock timing (except external\
    \ Victris 1000 ms reply budget and process safety / fabrication checks) is a reported measurement, never a gate assertion.\n\
    - Emit gate_policy=\"current_milestone_only_v1\" in the published artifact.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create openspec/change-proposals/v832-capstone-inputs.json\
    \ preserving V789-V831 lineage pins; print a flushed progress line.\n3. Implement python/carnot/reporting/v832_capstone.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Implement scripts/experiments/experiment_9860_v832_capstone.py\
    \ and tests/python/test_v832_capstone_9860.py in chunks of <=200 lines with flushed progress messages between tool calls.\n\
    5. Run all owned gating checks (100.0 percent statement coverage, ruff, ruff format, mypy --strict, spec coverage, AST\
    \ importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) and print\
    \ flushed progress lines before and after each check.\n6. Run bounded non-blocking health_run (affects_gate=false), publish\
    \ results/experiment_9860_v832_capstone.json, and verify milestone==\"2026.12.832\" and reconciliation_ready_score==1.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check,\
    \ ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9860), task_id (\"exp9860-capstone\"), milestone\
    \ (\"2026.12.832\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"no_model_load_v832_capstone\"\
    ), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v832_reconciliation or complete_disqualified_v832_reconciliation.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- reconciliation_ready_score: integer 0/1.\n- outcome_rows\
    \ (13 rows), rows (13 rows), per_unit_rows (13 rows), publication_gate_snapshot, unmet_gates, preserved_v831_reference,\
    \ historical_lineage_count, prmbench_science_summary, prmbench_cost_summary, prmbench_rust_parity_summary, shifted_learning_summary,\
    \ victris_summary, continuation_decisions, science_operands, owned_statement_coverage, gate_check_summary, preconditions_checked,\
    \ sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u\
    \ scripts/experiments/experiment_9860_v832_capstone.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
