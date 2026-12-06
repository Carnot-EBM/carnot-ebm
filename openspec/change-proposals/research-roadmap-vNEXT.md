# Carnot Research Roadmap v834: V833 Retained Runtime & 5-Source Transfer Heads (PRMBench+FEVER+QA+Dialogue+General), Unexposed qintongli/GSM-Plus Mathematical-Perturbation Authority & 3-Shard L_pad=512 GPU1 Logits, 900-Item Admission & Sealed TEST300 Minimum-Support Pure-CAL150 OOF-Quantile FST-CP/e-Closure/SAFER/SCoRE Audit, Math-to-Math Shifted Self-Learning (prmbench->gsmplus), GSM-Plus Native Service Cost & Pure-Rust Parity, and Victris v35

**Milestone:** 2026.12.834
**Created:** 2026-12-06 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.833, complete (`experiments_completed=13` in `results/operational_retro_2026_12_833.json`, `sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f`, `74.2 min` total, zero adversarial flags). `Exp9861` contract, `Exp9863` Victris `v34_exp9863` (`max_tick_ms=4.69716 <= 1000ms`), `Exp9864`/`Exp9866` shards, `Exp9867` 600-item admission (`diff<=1e-12`), `Exp9868` `PRMBench_Preview` static & 4-source transfer heads (`fitted_heads` `sha256:56beb38035c0ed65e823648251adc744283f1b1eb7800f1d28ffad793d61df24`, `disposition=passed`, `identity_issues=[]`), `Exp9869` shifted self-learning (`FEVER -> PRMBench`, `0.0` exit-73 resume diff), `Exp9870` sealed `TEST200` audit (`localized_contrastive_energy` beat `probability_length_rich` by `+0.0191` Brier `CI95 [+0.0045, +0.0335]` while AUROC tied `-0.46pp` honest null), `Exp9871` native service cost (`0.0` drift, `100%` parity, frozen-LLM Amdahl ceiling `7.93x`), `Exp9872` TAUTOLOGY-clean zero-unsafe pure-Rust parity (`8.88e-16` max diff, `12.37x` descriptive batch speedup, `0` unsafe), and `Exp9873` capstone (`milestone=2026.12.833`, G1-G4 all `true`, `unmet_gates=[]`) all passed cleanly under `gate_policy = current_milestone_only_v1`. `Exp9873` disqualified `Exp9862` (`milestone="2026.12.832"`) and `Exp9865` (`task_id="exp9865-prmbench-logits-a"`) on copy-paste metadata typos; V834 keeps both strictly diagnostic-only and adds explicit identity assertions to every task.
**Execution contract:** Exactly **13 tasks, Exp9874 through Exp9886**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V833 preserved queue](research-roadmap-v833-queue-preserved-20261206.yaml) (`sha256:46e8a04b67b5e67e32853d7549fd4299cc01ccb92fec1cb4a466efe441403ab8`) and [V833 preserved design](research-roadmap-v833-preserved-20261206.md) (`sha256:e939f4d070813b119ba006596ff70af41cf433b1c4f1e63f74809187c34b72a4`) are saved byte for byte alongside `openspec/change-proposals/v833-contract-inputs.json` (`sha256:26ccbdff2599e7e5e57fa4185a9aef0f13182d0cfd5ee2a24c455edef4cd3bca`), `openspec/change-proposals/v833-capstone-inputs.json` (`sha256:51bc35e5ac9b153fd7ecd955f400fafd6f99d2015eed84309e75297c59b740c7`), `results/operational_retro_2026_12_833.json` (`sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f`), and all V833 artifacts (`Exp9861`-`Exp9873`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V833 proved and why V834 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V833 Contract (`Exp9861`), Service Cost (`Exp9871`), Pure-Rust Parity (`Exp9872`), Capstone (`Exp9873`) | **ALL PASSED (`zero adversarial flags`):** 13/13 tasks completed in `74.2 min`; native service cost recorded `0.0` drift, `100%` parity, and `7.93x` frozen-LLM Amdahl ceiling; zero-unsafe pure-Rust parity reached `8.88e-16` max diff and `12.37x` descriptive batch speedup; `Exp9873` confirmed G1-G4 all `true` and caught `Exp9862`/`Exp9865` metadata typos. | V833 retro (`sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f`) flagged service-cost and dual-pass logit phase profiling plus GPU utilization/concurrency telemetry; V834 instruments all four GPU tasks (`Exp9877`-`Exp9879`, `Exp9884`) and adds explicit `milestone`/`task_id`/`experiment_id` assertions to every task. |
| `PRMBench_Preview` Sealed `TEST200` Audit (`Exp9868`-`Exp9870`) | **SIGNIFICANT BRIER WIN, HONEST AUROC NULL, AND EXACT `n_min` CERTIFICATION DIAGNOSIS:** `localized_contrastive_energy` (`0.9148` AUROC / `0.1131` Brier, `42/200` accepts) beat `probability_length_rich` (`0.9194` / `0.1322`, `7/200` accepts) by **`+0.0191` Brier (`CI95 [+0.0045, +0.0335]`)** and beat `legacy_raw_energy` (`0.8914` / `0.1378`) by **`+0.0247` Brier (`CI95 [+0.0077, +0.0418]`)**; `adaptive_localized_energy` jumped `+12.54pp` AUROC over `frozen_fever_prior`, and `adaptive_kan_tsl_refit` beat 1D legacy by `+12.63pp` AUROC. `Pure-CAL100 e-Closure` (`2610.35821`) certified all three alphas with lower accepted error on `localized_contrastive_energy` at every alpha (`11.58%` vs `14.85%` at `a=0.1`). | `GAP-ORACLE-DISTINCT` stays open on AUROC (`-0.46pp` tie). `Pure-CAL100 OOF-Quantile FST-CP` halted at step 1 (`q=0.10`, `n_acc=9`) because Clopper-Pearson at `alpha=0.10, delta=0.05` is mathematically impossible below `n_min = ceil(ln(0.05)/ln(0.90)) = 29`. V834 moves to 900-item unexposed `qintongli/GSM-Plus` (`CAL150`/`TEST300`) and starts `FST-CP` strictly at `q_start(alpha)` derived from `n_min(alpha, 0.05)` with zero `CAL150` leakage. |
| Victris `v34_exp9863` (`Exp9863`) | **PASSED OFFLINE (`victris_v34_ready_score=1`, `verdict_class=null`, `max_tick_ms=4.69716 <= 1000ms`):** qualified `CA-OCRC` (`2611.17059`), `BayesianPRM` (`2610.23223`), and `OCS` (OpenReview Sep 2026) across 34 generations. | Offline only (`arena-sim` absent); does not yet include `CCT` (`2609.10737`), `Conformal Thinking` (`2602.03814`), `ORCA` (`2604.01170`), or `CSPO` (OpenReview 2026). V834 `Exp9876` advances Victris to `v35_exp9876`. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`) + Conditional `alpha=0.10` Risk Certification on Perturbed Mathematical Reasoning (`qintongli/GSM-Plus`):** Carnot has audited general text, dialogue, QA, FEVER Wikipedia claims, and `PRMBench_Preview` step errors (`+0.0191` Brier gain), yet `GAP-ORACLE-DISTINCT` remains open on AUROC and `Pure-CAL` conditional `FST-CP` at `alpha=0.10` has never certified non-empty accepts due to V833's `q=0.10` (`n_acc=9 < n_min=29`) starting bug. Cached `qintongli/GSM-Plus` (`test` split) yields `1,317` unique `seed_question`s fitting `<=512` `Qwen3.8-27B` tokens on both arms with `0` overlap against all prior cohorts (`Exp9738`-`Exp9862`). Because wrong solutions are fluent unperturbed seed derivations, unconditional fluency fails while dual-pass localized contrastive energy targets the perturbed problem constraint directly. `Exp9875` seals 900 unique-seed items (`TRAIN450/CAL150/TEST300`, 5 perturbation types); `Exp9877`-`Exp9880` collect and admit all 900 items (`1,800` GPU1 forwards, `90` raw `.npy` pairs, `diff<=1e-12`); `Exp9881` seals 14 arms (8 GSM-Plus + 6 zero-shot 5-source transfer) with **Minimum-Support Pure-`CAL150` OOF-Quantile `FST-CP`** (`q_start` from `n_min=29`, zero `CAL150` leakage) plus `2610.35821` `e-Closure`; and `Exp9883` opens `TEST300` once (`N=300`, 10,000 draws, `seed=9875`).
2. **FR-06 / FR-11: Math-to-Math Continuous Self-Learning (`PRMBench_Preview -> GSM-Plus`) and Victris `v35_exp9876`:** `Exp9876` advances Victris to `v35_exp9876` with **Conformal Calibration Transfer (`CCT`, `2609.10737`, ICML 2026)**, **Conformal Thinking dual-threshold risk control (`2602.03814`, ICML 2026)**, **Online Reasoning Calibration (`ORCA`, `2604.01170`, COLM 2026)**, **CSPO (OpenReview 2026)**, and 35-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9882` runs causal delayed-block continuous self-learning across a math-to-math shift (`V833 PRMBench_Preview prior -> GSM-Plus STREAM450`, 15 blocks of 30) with local helper isolation, full-vector `adaptive_kan_tsl_refit`, real E2E-020 exit-73 crash recovery (`0.0` diff), and non-interfering V834 (`CCT`/`Conformal Thinking`/`ORCA`/`CSPO`/`PACR`) + V833-V825 shadows.
3. **FR-05 / FR-08 / NFR-01 / NFR-02: Native `flash_attn=True` `GSM-Plus` Complete-Service Cost, V833 Retro Profiling/Telemetry, Identity Hygiene, and TAUTOLOGY-Clean Pure-Rust Parity:** Every V834 task adds explicit owned tests asserting `milestone=="2026.12.834"`, exact `task_id`, and exact `experiment_id` to prevent V833 `Exp9862`/`Exp9865` metadata typos. `Exp9884` benchmarks 3 fresh GPU1 processes on 100 sealed `GSM-Plus` `TEST300` items (`0.0` drift, `100%` parity, monotonic phase profiler spans covering `model_setup`/`forward_pass`/`output_persistence`/`validation`/`orchestration`, explicit `gpu_telemetry` availability, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`) plus 2026 external hardware/Rust leads (`P-dit PIM` May 2026, `2606.25313` 1M p-bit multi-FPGA, `AndresCdo/kan-rust`, `dcharlot-physicalai-bmi/ferrotherm`). `Exp9885` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9885.rs`, `<=1e-12` across all 900 items, including Minimum-Support `OOF-Quantile FST-CP` + `e-Closure` + 5-source transfer), and `Exp9886` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.834"`).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V834. Generator weights stay frozen.

## Research recorded before experiment design

The V834 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-06 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Conformal Calibration Transfer (`CCT`)* — Doula ([`arXiv:2609.10737`](https://arxiv.org/abs/2609.10737), ICML 2026) | Active controller in `Exp9876` (`v35_exp9876`), transfer-calibration shadow in `Exp9882`/`Exp9883`, overhead in `Exp9884` | External 1000 ms reply gate only in `Exp9876`; never alters sealed `Exp9875` primary gates |
| *Conformal Thinking: Risk Control for Reasoning on a Compute Budget* ([`arXiv:2602.03814`](https://arxiv.org/abs/2602.03814), ICML 2026) & *Online Reasoning Calibration (`ORCA`)* ([`arXiv:2604.01170`](https://arxiv.org/abs/2604.01170), COLM 2026) | Active dual-threshold and online-calibration controllers in `Exp9876`, diagnostic summary in `Exp9881`, shadows in `Exp9882`, overhead in `Exp9884` | Frozen GGUF weights unchanged; zero extra generation tokens (`generated_tokens=0`) |
| *CSPO* & *PACR* (OpenReview 2026) & *CoLD* length debiasing / *BiPRM* (arXiv 2025-2026) | Active conformal clipping in `Exp9876` and shadow in `Exp9882` (`CSPO`); ascending-confidence slope feature (`PACR`) and counterfactual length-tertile debiasing (`CoLD`) in `Exp9875`/`Exp9880`/`Exp9882`/`Exp9883` | Strictly diagnostic on `TEST300`; never overrides preregistered primary bounds |
| *P-dit Probabilistic Ising Machine* (May 2026), *1M p-bit Multi-FPGA* (`2606.25313`), `AndresCdo/kan-rust`, `dcharlot-physicalai-bmi/ferrotherm`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph` | External hardware/solver operation map in `Exp9884` and pure-Rust cubic spline / EBM parity context in `Exp9885` | External leads only; zero local FPGA, ASIC, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained V826-V833 assets: Exp9774 L_pad=512 GPU1 runtime, Exp9868 PRMBench heads, Exp9838 FEVER heads, Exp9825 QA heads, Exp9812 dialogue heads, Exp9799 general heads, Exp9873 V833 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Minimum-Support Pure-CAL150 OOF-Quantile FST-CP (n_min=29) + 2610.35821 e-Closure + Explicit Identity Tests + Read-Only historical_contract_inputs.py"]
  C["Exp9874: V834 13-task contract, V780-V833 isolation, profiled phase spans & cached manifest parsing, retain 6 upstream assets"]
  A["Exp9875: Unexposed qintongli/GSM-Plus cohort authority (900 unique seed_questions, 5 perturbation types, <=512 tokens, 0 overlap, passing in-run cold replay)"]
  V["Exp9876: Victris v35 CCT (2609.10737), Conformal Thinking (2602.03814), ORCA (2604.01170), CSPO (OpenReview 2026), 35-Gen Conformal Elo"]
  SA["Exp9877: GSM-Plus Shard A (0:300, 600 GPU1 forwards, 30 raw pairs, GPU telemetry & phase profiler)"]
  SB["Exp9878: GSM-Plus Shard B (300:600, 600 GPU1 forwards, 30 raw pairs, GPU telemetry & phase profiler)"]
  SC["Exp9879: GSM-Plus Shard C (600:900, 600 GPU1 forwards, 30 raw pairs, GPU telemetry & phase profiler)"]
  M["Exp9880: Clean 900-item GSM-Plus admission + 90-pair float64 cold recompute (diff<=1e-12) + PACR/CoLD features + zero label access"]
  S["Exp9881: GSM-Plus prospective static & 5-source transfer heads (14 arms) + Minimum-Support Pure-CAL150 OOF-Quantile FST-CP + e-Closure / SAFER / SCoRE / SCRC"]
  L["Exp9882: Math-to-math shifted FR-11 self-learning (V833 PRMBench prior -> GSM-Plus STREAM450, adaptive_kan_tsl_refit) + E2E-020 exit-73 + V834-V825 shadows"]
  E["Exp9883: One-shot sealed GSM-Plus TEST300 audit (N=300, 10k bootstrap, seed=9875, GAP-ORACLE-DISTINCT + Minimum-Support FST-CP/e-Closure + 5 perturbation types + CoLD/PACR)"]
  K["Exp9884: Native flash_attn=True L_pad=512 GSM-Plus complete-service cost (3 GPU1 procs, 0.0 drift, 100% parity, GPU telemetry & phase profiler) + external HW/Rust map"]
  R["Exp9885: TAUTOLOGY-clean zero-unsafe pure-Rust GSM-Plus linear + KAN-TSL + 5-source transfer + Minimum-Support FST-CP/e-Closure/SAFER/SCoRE/SCRC scorer (<=1e-12 parity on 900 items)"]
  Z["Exp9886: Unconditional 13-outcome V834 capstone reconciliation (assert milestone==2026.12.834 & task_id identity, profiled phase spans) preserving V789-V833 lineage"]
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
  C -. "static & 5-source transfer head authorities" .-> S
  C -. "online & PRMBench-head authorities" .-> L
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

Labels stay strictly outside model inputs. `Exp9875` seals `GSM-Plus` `TRAIN450/CAL150/TEST300` roles before label derivation, `Exp9877`-`Exp9882`, `Exp9884`, and `Exp9885` keep `TEST300` labels strictly unopened, and `Exp9883` opens `TEST300` labels once after authenticating `Exp9881` and `Exp9882` seals. All four GPU tasks (`Exp9877`-`Exp9879`, `Exp9884`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V834 Contract (Retaining 6 Passed Upstream Assets), Unexposed `qintongli/GSM-Plus` Authority, and Victris v35 (Exp9874–Exp9876)

`Exp9874` qualifies the 13-task V834 (`2026.12.834`) contract, isolates V780-V833 data-driven in `v834-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all six passed upstream assets (`Exp9774` runtime, `Exp9868` PRMBench heads, `Exp9838` FEVER heads, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads) plus `Exp9873` V833 lineage, keeps `Exp9862`/`Exp9865` strictly diagnostic-only, and records profiled phase spans and cached manifest parsing.

`Exp9875` seals 900 completely unexposed unique-`seed_question` mathematical-perturbation items from cached `qintongli/GSM-Plus` (`test` split, `1,317` eligible unique seeds `<=512` `Qwen3.8-27B` tokens on both arms, `0` 12-word shingle overlap against `Exp9738`-`Exp9862`, `50/50` correct vs adversarial unperturbed seed derivation, `180` items per each of the 5 perturbation types, `TRAIN450/CAL150/TEST300`, 3 balanced 300-item shards, fresh `"9875:rank:"` ranking & `seed=9875`, explicit tokenizer-metadata `target_model`, preregistered **Minimum-Support OOF-Quantile `FST-CP`** + **`2610.35821` e-Closure** + **`CoLD`/`PACR`** diagnostic anchors, and passing in-run `outside_checkout_cold_replay`).

`Exp9876` advances FR-11 continuous self-learning in Victris from `v34_exp9863` to `v35_exp9876` without modifying older Victris modules, integrating **Conformal Calibration Transfer (`CCT`, `2609.10737`)**, **Conformal Thinking dual-threshold control (`2602.03814`)**, **Online Reasoning Calibration (`ORCA`, `2604.01170`)**, **CSPO (OpenReview 2026)**, and 35-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — Complete 3-Shard Deterministic `L_pad=512` `GSM-Plus` GPU1 Logits and Clean 900-Item Admission (Exp9877–Exp9880)

`Exp9877`, `Exp9878`, and `Exp9879` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three `GSM-Plus` shards (`0:300`, `300:600`, `600:900`; 600 live GPU1 forwards and 30 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, full `gpu_telemetry` with explicit `status`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, monotonic phase profiler spans covering `model_setup`/`forward_pass`/`output_persistence`/`validation`/`orchestration`, and explicit `milestone`/`task_id`/`experiment_id` owned assertions).

`Exp9880` admits all 900 `GSM-Plus` dual-pass items across Shards A/B/C, cold-recomputes all 90 archived raw `.npy` pairs in float64 (`max_abs_recompute_diff <= 1e-12`), enforces `label_access_count=0`, verifies `PACR` ascending-confidence-slope and `CoLD` length-debiasing feature schemas, and publishes hashed static (`TRAIN450/CAL150/TEST300`) and online (`STREAM450` = 15 blocks of 30) views.

## Phase 3 — `GSM-Plus` Prospective Static & 5-Source Transfer Heads (Minimum-Support Pure-`CAL150` OOF-Quantile `FST-CP` + `e-Closure`), Math-to-Math Shifted Self-Learning (`PRMBench -> GSM-Plus`), and Sealed `TEST300` Audit (Exp9881–Exp9883)

`Exp9881` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `GSM-Plus` `TRAIN450/CAL150`, sealing 14 prospective arms (8 GSM-Plus-trained arms including `kan_tsl_energy` anchored by `2503.01195` & `KAEM` `2506.14167` + 6 zero-shot 5-source transfer arms from `PRMBench/FEVER/QA/dialogue/general -> gsmplus`), comparing Lane A (`SAFER`/`SCoRE`/`SCRC`) against **Lane B (Zero-Leakage Pure-`CAL150`: 5-fold OOF `TRAIN450` temperature + Minimum-Support OOF-Quantile `FST-CP` starting at `n_min(alpha, delta) = ceil(ln(delta)/ln(1-alpha))` + `2610.35821` e-Closure marginal risk control)** strictly before `TEST300` access.

`Exp9882` runs causal delayed-block FR-11 shifted continuous self-learning (**math-to-math shift: `V833 PRMBench_Preview prior -> GSM-Plus STREAM450`**, 15 blocks of 30) with local helper isolation, full-vector `adaptive_kan_tsl_refit`, real fresh-subprocess E2E-020 exit-73 crash recovery (`0.0` diff), and non-interfering V834 (`CCT` `2609.10737` / `Conformal Thinking` `2602.03814` / `ORCA` `2604.01170` / `CSPO` / `PACR`) + V833-V825 shadows.

`Exp9883` authenticates `Exp9881` and `Exp9882` prediction seals before opening `Exp9875`'s `GSM-Plus` `TEST300` labels once (`N=300`, 10,000 paired bootstrap draws, `seed=9875`, `tail=0.025`), auditing `GAP-ORACLE-DISTINCT`, **Minimum-Support Pure-`CAL150` OOF-Quantile `FST-CP`** (`alpha=0.10` conditional risk breakthrough test) vs `2610.35821` `e-Closure` (marginal wrong-submission loss) vs `SAFER`/`SCoRE`/`SCRC`, 5-source transfer (`PRMBench` vs `FEVER/QA/dialogue/general`), math-to-math shifted self-learning, all 5 perturbation categories, `CoLD` length-tertile debiasing slices, `PACR` slope diagnostics, `2606.29054` CRC feasibility, and all 300 per-unit rows.

## Phase 4 — Native `flash_attn=True` `GSM-Plus` Complete-Service Cost, TAUTOLOGY-Clean Pure-Rust Parity, and Unconditional V834 Capstone (Exp9884–Exp9886)

`Exp9884` benchmarks 3 fresh GPU1 processes on the first 100 sealed `GSM-Plus` `TEST300` items (`600` live forwards, `0.0` drift, `100%` native parity, full `gpu_telemetry` with explicit `status`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, explicit monotonic phase profiler spans per V833 retro), measures V834 guard/adaptation overhead, computes Amdahl ceilings, and maps 2026 external hardware/Rust leads (`P-dit PIM`, `2606.25313`, `AndresCdo/kan-rust`, `dcharlot-physicalai-bmi/ferrotherm`, `srigas/jaxKAN`, Extropic, Logical Intelligence).

`Exp9885` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9885.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all 900 admitted `GSM-Plus` items across linear, KAN-TSL, 5-source transfer, and both Lane A and Lane B (**Minimum-Support Pure-`CAL150` OOF-Quantile `FST-CP` + `2610.35821` e-Closure**) thresholds (`<=1e-12` float64 parity, `100%` decision agreement, zero label access, single top-level `max_abs_prob_diff_all_heads` + nested `parity_breakdown`).

`Exp9886` unconditionally reconciles all 13 V834 outcomes (`Exp9874`-`Exp9886`), recomputes stable G1-G4 via `scripts/publication_gate.py --json`, preserves V789-V833 lineage read-only with rollover-safe authentication, explicitly asserts `milestone == "2026.12.834"` and exact `task_id` identity on every outcome row, profiles reconciliation phase spans and cached manifest parsing, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V835.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 14-arm fitting + 5-fold OOF Minimum-Support Pure-`CAL150` `FST-CP` + `e-Closure` sweep, 10,000-draw bootstrap, real E2E-020 exit-73 recovery, Rust `cargo build --release`/`test`/`clippy`, and `qintongli/GSM-Plus` cohort sealing. |
| Private disk | At least 15 GiB free for 90 fresh `GSM-Plus` raw dual-pass `.npy` logit pairs, hashed sidecars, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9877`-`Exp9879` `GSM-Plus` Shards A/B/C and `Exp9884` `GSM-Plus` service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`), logging explicit `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and monotonic phase profiler spans. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9877`-`Exp9879`, `Exp9884`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9876` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `P-dit PIM` (May 2026), `2606.25313` 1M p-bit multi-FPGA, `AndresCdo/kan-rust`, `dcharlot-physicalai-bmi/ferrotherm`, `KAEM` (`2506.14167`), `2602.02056` FPGA KAN online learning, `2512.12850` KANELÉ, `2602.15985` FPGA-ASIC Ising co-design, Extropic `Z1`/`THRML`/`Thermalizers`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (<=60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, explicitly asserts `milestone=="2026.12.834"`, exact `task_id`, and exact `experiment_id` in owned tests, emits explicit `target_model` provenance, monotonic `phase_timings_s`, and `runner_identity` (plus `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection` on GPU tasks), checks `adversarial_verify.py --json` via `verifier_check` (`max_severity==0`), and records required field `health_run`.

`Exp9874` uses Claude Opus (`max_turns=100`) for read-only contract isolation, phase profiling, and six-asset retention. Formulaic `GSM-Plus` cohort sealing, `GSM-Plus` Shards A/B/C, 900-item admission, and TAUTOLOGY-clean pure-Rust scorer parity (`Exp9875`, `Exp9877`, `Exp9878`, `Exp9879`, `Exp9880`, `Exp9885`) use Codex `gpt-6.1-sol`. Victris v35, `GSM-Plus` prospective static/transfer energy, math-to-math shifted self-learning, sealed `GSM-Plus` `TEST300` audit, `GSM-Plus` native service cost, and capstone reconciliation (`Exp9876`, `Exp9881`, `Exp9882`, `Exp9883`, `Exp9884`, `Exp9886`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9874`, `Exp9876`, and `Exp9886` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9874-contract | None; authenticate own inputs |
| exp9875-gsmplus-cohort-authority | exp9874-contract.contract_ready_score |
| exp9876-victris-cct-conformal-thinking-orca | None; authenticate own inputs |
| exp9877-gsmplus-logits-a | exp9874-contract.v826_runtime_retained_score; exp9875-gsmplus-cohort-authority.gsmplus_cohort_authority_ready_score |
| exp9878-gsmplus-logits-b | exp9874-contract.v826_runtime_retained_score; exp9875-gsmplus-cohort-authority.gsmplus_cohort_authority_ready_score |
| exp9879-gsmplus-logits-c | exp9874-contract.v826_runtime_retained_score; exp9875-gsmplus-cohort-authority.gsmplus_cohort_authority_ready_score |
| exp9880-gsmplus-admission | exp9875-gsmplus-cohort-authority.gsmplus_cohort_authority_ready_score; exp9877-gsmplus-logits-a.gsmplus_logits_a_ready_score; exp9878-gsmplus-logits-b.gsmplus_logits_b_ready_score; exp9879-gsmplus-logits-c.gsmplus_logits_c_ready_score |
| exp9881-gsmplus-prospective-energy | exp9880-gsmplus-admission.gsmplus_admission_ready_score; exp9874-contract.static_methods_ready_score; exp9874-contract.v833_prmbench_heads_retained_score; exp9874-contract.v831_fever_heads_retained_score; exp9874-contract.v830_qa_heads_retained_score; exp9874-contract.v829_dialogue_heads_retained_score; exp9874-contract.v828_general_heads_retained_score |
| exp9882-gsmplus-shifted-self-learning | exp9880-gsmplus-admission.gsmplus_admission_ready_score; exp9874-contract.online_methods_ready_score; exp9874-contract.v833_prmbench_heads_retained_score |
| exp9883-gsmplus-decision-audit | exp9880-gsmplus-admission.gsmplus_admission_ready_score; exp9881-gsmplus-prospective-energy.gsmplus_static_predictions_ready_score; exp9882-gsmplus-shifted-self-learning.gsmplus_online_predictions_ready_score |
| exp9884-gsmplus-complete-cost | exp9874-contract.v826_runtime_retained_score; exp9881-gsmplus-prospective-energy.gsmplus_static_predictions_ready_score; exp9882-gsmplus-shifted-self-learning.gsmplus_online_predictions_ready_score |
| exp9885-gsmplus-rust-parity | exp9880-gsmplus-admission.gsmplus_admission_ready_score; exp9881-gsmplus-prospective-energy.gsmplus_static_predictions_ready_score |
| exp9886-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9874 through Exp9886, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9874-contract | results/experiment_9874_v834_contract.json |
| 2 | 1 | exp9875-gsmplus-cohort-authority | results/experiment_9875_v834_gsmplus_cohort_authority.json |
| 3 | 1 | exp9876-victris-cct-conformal-thinking-orca | results/experiment_9876_v834_victris_cct_conformal_thinking_orca.json |
| 4 | 2 | exp9877-gsmplus-logits-a | results/experiment_9877_v834_gsmplus_logits_a.json |
| 5 | 2 | exp9878-gsmplus-logits-b | results/experiment_9878_v834_gsmplus_logits_b.json |
| 6 | 2 | exp9879-gsmplus-logits-c | results/experiment_9879_v834_gsmplus_logits_c.json |
| 7 | 2 | exp9880-gsmplus-admission | results/experiment_9880_v834_gsmplus_admission.json |
| 8 | 3 | exp9881-gsmplus-prospective-energy | results/experiment_9881_v834_gsmplus_prospective_energy.json |
| 9 | 3 | exp9882-gsmplus-shifted-self-learning | results/experiment_9882_v834_gsmplus_shifted_self_learning.json |
| 10 | 3 | exp9883-gsmplus-decision-audit | results/experiment_9883_v834_gsmplus_decision_audit.json |
| 11 | 4 | exp9884-gsmplus-complete-cost | results/experiment_9884_v834_gsmplus_complete_cost.json |
| 12 | 4 | exp9885-gsmplus-rust-parity | results/experiment_9885_v834_gsmplus_rust_parity.json |
| 13 | 4 | exp9886-capstone | results/experiment_9886_v834_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py --strict`, `audit_roadmap_gates.py`, `canonical_url_lint.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.834
milestone_title: V833 Retained Runtime & 5-Source Transfer Heads (PRMBench+FEVER+QA+Dialogue+General), Unexposed qintongli/GSM-Plus
  Mathematical-Perturbation Authority & 3-Shard L_pad=512 GPU1 Logits, 900-Item Admission & Sealed TEST300 Minimum-Support
  Pure-CAL150 OOF-Quantile FST-CP/e-Closure/SAFER/SCoRE Audit, Math-to-Math Shifted Self-Learning (prmbench->gsmplus), GSM-Plus
  Native Service Cost & Pure-Rust Parity, and Victris v35
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9874-contract
  title: 'Exp9874: Qualify 13-task V834 contract with read-only historical_contract_inputs.py (V780-V833 isolation), profiled
    phase spans & cached manifest parsing, and retain Exp9774 runtime plus all five passed transfer head authorities (Exp9868
    PRMBench, Exp9838 FEVER, Exp9825 QA, Exp9812 dialogue, Exp9799 general)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9874_v834_contract.json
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
  prompt: "CONTEXT:\nV833 (2026.12.833) completed all 13 tasks in 74.2 min with zero adversarial flags (results/operational_retro_2026_12_833.json,\
    \ sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f).\nExp9861 contract, Exp9863 Victris v34 (max_tick_ms=4.69716),\
    \ Exp9864/Exp9866 shards, Exp9867 admission, Exp9868 PRMBench static & 4-source transfer heads (disposition=passed, identity_issues=[]),\
    \ Exp9869 shifted self-learning, Exp9870 sealed TEST200 audit (localized_contrastive_energy beat probability_length_rich\
    \ by +0.0191 Brier CI95 [+0.0045, +0.0335] while AUROC tied -0.46pp honest null), Exp9871 native service cost (0.0 drift,\
    \ 7.93x Amdahl ceiling), Exp9872 pure-Rust parity (8.88e-16 max diff, 12.37x speedup, 0 unsafe), and Exp9873 capstone\
    \ (milestone=2026.12.833, G1-G4 all true) all passed cleanly.\nExp9873 mechanically caught two copy-paste identity defects:\
    \ Exp9862 wrote stale milestone=\"2026.12.832\" and Exp9865 wrote stale task_id=\"exp9865-prmbench-logits-a\", disqualifying\
    \ both in Exp9873. V834 keeps Exp9862 and Exp9865 strictly diagnostic-only and adds explicit milestone/task_id/experiment_id\
    \ identity checks to every task.\nAll preserved and retained assets on disk:\n- Preserved V833 design: openspec/change-proposals/research-roadmap-v833-preserved-20261206.md\
    \ (sha256:e939f4d070813b119ba006596ff70af41cf433b1c4f1e63f74809187c34b72a4)\n- Preserved V833 queue: openspec/change-proposals/research-roadmap-v833-queue-preserved-20261206.yaml\
    \ (sha256:46e8a04b67b5e67e32853d7549fd4299cc01ccb92fec1cb4a466efe441403ab8)\n- V833 contract inputs: openspec/change-proposals/v833-contract-inputs.json\
    \ (sha256:26ccbdff2599e7e5e57fa4185a9aef0f13182d0cfd5ee2a24c455edef4cd3bca)\n- V833 capstone inputs: openspec/change-proposals/v833-capstone-inputs.json\
    \ (sha256:51bc35e5ac9b153fd7ecd955f400fafd6f99d2015eed84309e75297c59b740c7)\n- V833 capstone: results/experiment_9873_v833_capstone.json\
    \ (sha256:6ce93e9098358f21fe319ba81903f128802ce8c923d8b86e2219d61735ca870b)\n- Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n- Exp9799 frozen general heads: results/experiment_9799_v828_prospective_contrastive_energy.json\
    \ (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d)\n- Exp9812 frozen dialogue heads: results/experiment_9812_v829_dialogue_prospective_energy.json\
    \ (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711)\n- Exp9825 frozen QA heads: results/experiment_9825_v830_qa_prospective_energy.json\
    \ (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a)\n- Exp9838 frozen FEVER heads: results/experiment_9838_v831_fever_prospective_energy.json\
    \ (sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830)\n- Exp9868 frozen PRMBench heads: results/experiment_9868_v833_prmbench_prospective_energy.json\
    \ (sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75, fitted_heads sha256:56beb38035c0ed65e823648251adc744283f1b1eb7800f1d28ffad793d61df24)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v833_contract.py (READ-ONLY passed V833 reference)\n- python/carnot/reporting/v833_contract_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9861_v833_contract.py (READ-ONLY)\n- openspec/change-proposals/v833-contract-inputs.json\
    \ (READ-ONLY)\n- python/carnot/reporting/historical_contract_inputs.py (READ-ONLY; NEVER modify)\n- research-roadmap.yaml\
    \ and openspec/change-proposals/research-roadmap-vNEXT.md (active V834 contract once activated)\n\nTASK:\nQualify the\
    \ 13-task V834 (2026.12.834) contract (Exp9874-Exp9886) without modifying historical_contract_inputs.py or any pre-existing\
    \ shared Python module.\n1. Create ONLY new V834-owned files:\n   - openspec/capabilities/v834-contract-9874/spec.md\n\
    \   - openspec/change-proposals/v834-contract-inputs.json\n   - python/carnot/reporting/v834_contract_evidence.py\n  \
    \ - python/carnot/reporting/v834_contract.py\n   - scripts/experiments/experiment_9874_v834_contract.py\n   - tests/python/test_v834_contract_9874.py\n\
    2. Isolate V780-V833 historical lineage data-driven inside openspec/change-proposals/v834-contract-inputs.json (reading\
    \ historical_contract_inputs.py read-only and authenticating Exp9873 + preserved V833 design/queue). Assert historical_contract_inputs.py\
    \ is unmodified.\n3. Verify exact byte-for-byte embedded YAML parity between research-roadmap.yaml (activated V834 queue)\
    \ and openspec/change-proposals/research-roadmap-vNEXT.md, verify all 13 tasks Exp9874-Exp9886, verify prompt brace formatting,\
    \ verify all structured gated_on fields match upstream REQUIRED ARTIFACT FIELDS, and verify four-field prior_failures\
    \ compliance.\n4. Directly authenticate and retain all six passed upstream assets (Exp9774 runtime, Exp9799 general heads,\
    \ Exp9812 dialogue heads, Exp9825 QA heads, Exp9838 FEVER heads, Exp9868 PRMBench heads) plus V833 lineage (Exp9873) and\
    \ method authorities (source_ready_score, static_methods_ready_score, online_methods_ready_score, replay_authority_ready_score).\
    \ Keep Exp9862 and Exp9865 strictly diagnostic-only (never retained as positive cohort/shard authorities).\n5. Address\
    \ V833 retro actions: record explicit disjoint monotonic phase_timings_s (launch, input_load, validation, compute, publication)\
    \ and profile content-hash-validated cached manifest parsing vs uncached parsing (reported measurement only; never a pass/fail\
    \ gate).\n6. Use AST-only import inspection so zero pre-existing modules import V834 files. Assert milestone == \"2026.12.834\"\
    , task_id == \"exp9874-contract\", and experiment_id == 9874 in owned tests.\n\nVALIDATION GATE POLICY (operator decision\
    \ 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n\
    1. Gates and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code\
    \ that this milestone creates or changes. Those checks include every existing test that imports a changed module. If there\
    \ is nothing to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The\
    \ artifact field health_run is required: record what ran, and every failure and timeout. A health run result never changes\
    \ a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING\
    \ CODE TO READ FIRST files and emit a flushed progress line (`print(..., flush=True)`) before and after reading.\n2. Create\
    \ openspec/capabilities/v834-contract-9874/spec.md and openspec/change-proposals/v834-contract-inputs.json isolating V780-V833\
    \ lineage and all retained upstream SHA256 pins; print a flushed progress line.\n3. Implement python/carnot/reporting/v834_contract_evidence.py\
    \ and python/carnot/reporting/v834_contract.py in chunks of <=200 lines with flushed progress messages between tool calls.\n\
    4. Implement scripts/experiments/experiment_9874_v834_contract.py and tests/python/test_v834_contract_9874.py in chunks\
    \ of <=200 lines with flushed progress messages between tool calls.\n5. Run all owned gating checks (pytest with 100.0\
    \ percent statement coverage, ruff check, ruff format --check, mypy --strict, spec coverage, AST importer check, cold\
    \ replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) and emit a flushed progress\
    \ line before and after each check.\n6. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9874_v834_contract.json,\
    \ and print a final flushed summary line.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include an owned unit test explicitly asserting\
    \ artifact milestone == \"2026.12.834\", exact task_id, and exact integer experiment_id BEFORE publishing the canonical\
    \ deliverable JSON.\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format\
    \ --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9874), task_id (\"exp9874-contract\"), milestone\
    \ (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate (\"no_model_load_v834_contract\"\
    ), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"not_applicable_no_model_load\"), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, cached_manifest_profile, health_run.\n- honest_verdict: complete_positive_v834_contract or complete_disqualified_v834_contract.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- contract_ready_score: integer 0/1.\n- v826_runtime_retained_score:\
    \ integer 0/1.\n- v828_general_heads_retained_score: integer 0/1.\n- v829_dialogue_heads_retained_score: integer 0/1.\n\
    - v830_qa_heads_retained_score: integer 0/1.\n- v831_fever_heads_retained_score: integer 0/1.\n- v833_prmbench_heads_retained_score:\
    \ integer 0/1.\n- v833_lineage_retained_score: integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score:\
    \ integer 0/1.\n- online_methods_ready_score: integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- historical_contract_inputs_unmodified\
    \ (true), preserved_v833_reference, retained_exp9774_reference, retained_exp9799_reference, retained_exp9812_reference,\
    \ retained_exp9825_reference, retained_exp9838_reference, retained_exp9868_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9874_v834_contract.py --date {date}. Do NOT\
    \ push. Do NOT modify scripts/research_conductor.py."
- id: exp9875-gsmplus-cohort-authority
  title: 'Exp9875: Seal 900 completely unexposed, unique-seed-question mathematical-perturbation reasoning items from cached
    qintongli/GSM-Plus (<=512 Qwen3.8-27B tokens on both arms, 50/50 correct/adversarial across 5 perturbation types, TRAIN450/CAL150/TEST300,
    Minimum-Support OOF-Quantile FST-CP + 2610.35821 e-Closure preregistered, passing in-run cold replay)'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9875_v834_gsmplus_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9874-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9849-prmbench-cohort-authority
    verdict: complete_disqualified_v832_prmbench_cohort_authority
    addressed_by: 'In V832, Exp9849 (results/experiment_9849_v832_prmbench_cohort_authority.json, sha256:e5331edc054717237c2635b89f7470b3edf78afb1128f9681a532ad1b930ba7f)
      passed every code, test, 100 percent coverage, lint, mypy, spec, verifier, row-lint, and outside_checkout_cold_replay
      (returncode=0) gate. It failed solely on cohort_admission (eligible_candidate_count=88 < 600) because prmbench_cohort_authority_9849.py
      applied exposure_policy=''prior public roster included regardless of verdict'', which swept in Exp9843''s un-evaluated,
      label-unopened, zero-forward public_roster.json (sha256:4eb1c021f0a0d7f5ac94392a8a6955d48d57c31646123aa7ef69cdab71e6d546)
      and rejected 610 of PRMBench_Preview''s 693 eligible questions. Exp9862 implements the Authenticated Evaluated-Exposure
      Rule: every actually-evaluated prior cohort (Exp9738, Exp9750, Exp9763, Exp9794, Exp9804, Exp9817, Exp9830) stays strictly
      in the exposure set, while Exp9843''s un-evaluated roster is excluded ONLY after cryptographically authenticating Exp9843
      (ready=0, evaluator_labels_unopened=true), Exp9844-Exp9846 (blocked_gate_check_failed, duration_s=0.0), Exp9849 (item_count=0,
      evaluator_labels_unopened=true), and Exp9851-Exp9853 (blocked_gate_check_failed, duration_s=0.0), proving zero PRMBench
      items were ever forwarded or had labels opened.'
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nIn V833, Exp9870 audited hitsmy/PRMBench_Preview (TEST200) and closed with an honest scientific null\
    \ on AUROC (-0.46pp) despite a statistically significant Brier gain (+0.0191 CI95 [+0.0045, +0.0335]). Exp9873 directed\
    \ V834 to preserve the closed PRMBench null and preregister a fresh, completely unexposed independent reasoning corpus\
    \ before label access.\nDirect disk verification with the exact frozen Qwen3.8-27B GGUF tokenizer (vocab_only=True, zero\
    \ GPU) confirms cached qintongli/GSM-Plus (test split, 10,552 rows) provides 1,317 unique seed_questions with valid distinct\
    \ (solution, seed_solution, answer != seed_answer) fitting <=512 tokens on BOTH conditional (\"Question: <question>\\\
    nSolution:\\n<candidate>\") and unconditional (\"Solution:\\n<candidate>\") arms (max of per-seed min token length = 509)\
    \ across 5 crisp arithmetic/algebraic perturbation types (numerical substitution: 1,244; digit expansion: 1,213; integer-decimal-fraction\
    \ conversion: 633; adding operation: 1,265; reversing operation: 1,288), with 0/1,317 12-word shingle overlap against\
    \ every prior cohort (Exp9738-Exp9862).\nBecause seed_solution is a syntactically valid, fluent math derivation for the\
    \ unperturbed seed problem, unconditional fluency cannot detect it \u2014 directly testing dual-pass conditional-vs-unconditional\
    \ localized contrastive energy!\nV833 forensic audit also proved why Pure-CAL100 OOF-Quantile FST-CP halted on step 1:\
    \ starting at q=0.10 (n_acc=9 on CAL100) is mathematically impossible to pass Clopper-Pearson at alpha=0.10, delta=0.05\
    \ because n_min(0.10, 0.05) = ceil(ln(0.05)/ln(0.90)) = 29 even with 0 errors! Moving to N=900 (TRAIN450/CAL150/TEST300)\
    \ and preregistering Minimum-Support OOF-Quantile FST-CP starting strictly at q_start(alpha) = max(0.25, ceil((n_min(alpha,\
    \ delta) + 5) / 150) rounded to 0.05) preserves zero CAL150 leakage while eliminating the impossible small-n cliff.\n\n\
    EXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prmbench_cohort_authority_9862.py (READ-ONLY V833 reference \u2014\
    \ note its stale milestone=\"2026.12.832\" bug, which V834 fixes with explicit identity assertions)\n- scripts/experiments/experiment_9862_v833_prmbench_cohort_authority.py\
    \ (READ-ONLY)\n- python/carnot/reporting/fever_gold_cohort_authority_9830.py (READ-ONLY passed 900-item TRAIN450/CAL150/TEST300\
    \ reference)\n\nTASK:\nCreate V834-owned GSM-Plus cohort authority modules without modifying any pre-existing shared Python\
    \ files:\n- openspec/capabilities/gsmplus-cohort-authority-9875/spec.md\n- python/carnot/reporting/gsmplus_cohort_authority_9875.py\n\
    - scripts/experiments/experiment_9875_v834_gsmplus_cohort_authority.py\n- tests/python/test_gsmplus_cohort_authority_9875.py\n\
    1. Load cached qintongli/GSM-Plus (test split, download_mode=\"reuse_cache_if_exists\", local cache SHA256 pinned). Filter\
    \ to non-empty distinct (question, solution, seed_solution, answer != seed_answer, neither \"None\") across the 5 perturbation\
    \ types (numerical substitution, digit expansion, integer-decimal-fraction conversion, adding operation, reversing operation).\n\
    2. Authenticate exact Qwen3.8-27B GGUF tokenizer metadata (vocab_only=True, zero inference weights loaded, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ and emit explicit target_model provenance (inference_invoked=false, inference_weights_loaded=false, role=\"gguf_tokenizer_metadata_only\"\
    ). Filter strictly to rows where BOTH conditional and unconditional prompts for BOTH solution and seed_solution fit <=512\
    \ tokens.\n3. Run a fast bounded corpus-only 12-word shingle exposure scan over ALL prior cohort rosters (Exp9738, Exp9750,\
    \ Exp9763, Exp9794, Exp9804, Exp9817, Exp9830, Exp9843, Exp9862) confirming zero overlap.\n4. Select exactly 900 unique\
    \ seed_questions (1 item per unique seed_question -> zero seed leakage across splits!), balanced 180 per each of the 5\
    \ perturbation types, using deterministic fresh \"9875:rank:\" SHA256 ranking and seed=9875. Seal TRAIN450 (450), CAL150\
    \ (150), TEST300 (300) and 3 balanced 300-item shards (0:300, 300:600, 600:900) BEFORE opening/assigning balanced 50/50\
    \ candidate labels (450 correct solution label=0, 450 adversarial seed_solution label=1; balanced 50/50 within each split\
    \ and each perturbation type) into a separate sealed evaluator_labels.json vault kept strictly unopened by public roster\
    \ consumers.\n5. Preregister in protocol metadata: (a) localized_contrastive_energy primary vs fair probability_length_rich\
    \ (GAP-ORACLE-DISTINCT), (b) Lane A (SAFER Clopper-Pearson, SCoRE 2603.24704, Hoeffding SCRC), (c) Lane B Zero-Leakage\
    \ Pure-CAL150: 5-fold OOF TRAIN450 temperature + Minimum-Support OOF-Quantile FST-CP (2609.37493 / CARE 2606.08969, starting\
    \ strictly at q_start(alpha) derived from n_min(alpha, delta) = ceil(ln(delta)/ln(1-alpha)) with zero CAL150 access) +\
    \ Bai & Ramdas e-Closure (2610.35821) for marginal wrong-submission loss, and (d) CoLD length-debiasing + PACR step-confidence-slope\
    \ diagnostic anchors.\n6. Verify outside-checkout cold replay passes (returncode==0) inside the published invocation BEFORE\
    \ publishing. Explicitly assert milestone == \"2026.12.834\", task_id == \"exp9875-gsmplus-cohort-authority\", and experiment_id\
    \ == 9875 in owned tests.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and\
    \ print a flushed progress line before and after reading.\n2. Create openspec/capabilities/gsmplus-cohort-authority-9875/spec.md\
    \ and write python/carnot/reporting/gsmplus_cohort_authority_9875.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write scripts/experiments/experiment_9875_v834_gsmplus_cohort_authority.py and tests/python/test_gsmplus_cohort_authority_9875.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run the cohort authority sealing script,\
    \ verifying 900 unique seed_questions, <=512 tokens, 0 overlap, 50/50 balance, unopened vault, and passing in-run outside_checkout_cold_replay;\
    \ emit flushed progress lines before and after each stage.\n5. Run all owned gating checks (100.0 percent coverage, ruff,\
    \ format, mypy --strict, spec coverage, AST importer check, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict) and bounded post-gate health_run (affects_gate=false), then publish results/experiment_9875_v834_gsmplus_cohort_authority.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.834\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9875), task_id\
    \ (\"exp9875-gsmplus-cohort-authority\"), milestone (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v834_gsmplus_cohort_authority\"), inference_substrate_class (\"no_model_load\"\
    ), MODEL_SPECS ([]), target_model (tokenizer-metadata dict with inference_invoked=false, inference_weights_loaded=false,\
    \ GGUF sha256), generated_tokens (0), verifier_is_oracle (false), random_seed (9875), reproducibility_checksum, methodology,\
    \ runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v834_gsmplus_cohort_authority\
    \ or complete_disqualified_v834_gsmplus_cohort_authority.\n- verdict_class: positive | disqualified | blocked | null |\
    \ partial.\n- gsmplus_cohort_authority_ready_score: integer 0/1.\n- item_count (900), unique_seed_question_count (900),\
    \ eligible_candidate_count, max_total_tokens (<=512), exposure_overlap_count (0), perturbation_type_counts, split_counts\
    \ (TRAIN450/CAL150/TEST300), roles_sealed_before_label_access (true), evaluator_labels_unopened (true), public_roster_reference,\
    \ evaluator_labels_reference, preregistered_protocol, outside_checkout_cold_replay, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9875_v834_gsmplus_cohort_authority.py --date\
    \ {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9876-victris-cct-conformal-thinking-orca
  title: 'Exp9876: Advance Victris continuous self-learning (FR-11) to v35_exp9876 with Conformal Calibration Transfer (CCT,
    2609.10737, ICML 2026), Conformal Thinking Dual-Threshold Control (2602.03814, ICML 2026), Online Reasoning Calibration
    (ORCA, 2604.01170, COLM 2026), CSPO (OpenReview 2026), and 35-Gen Conformal Elo'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 10
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9876_v834_victris_cct_conformal_thinking_orca.json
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
  prompt: 'CONTEXT:

    In V833, Exp9863 (results/experiment_9863_v833_victris_caocrc_bayesianprm_ocs.json, sha256:baf1cbe15e9bf2304ddc438f2466f1a483e66bccebe50212cd6587e5dce02009)
    qualified Victris v34_exp9863 cleanly offline (victris_v34_ready_score=1, verdict_class=null, max_tick_ms=4.69716 <= 1000ms,
    34 generations) integrating CA-OCRC (2611.17059), BayesianPRM (2610.23223), and OCS (OpenReview Sep 2026).

    V834 advances continuous self-learning (FR-11) in Victris to v35_exp9876 without modifying any older Victris modules,
    incorporating four verified 2026 advances from our V834 literature scan:

    1. Conformal Calibration Transfer (CCT, Doula, arXiv:2609.10737, ICML 2026): transfers conformal calibration from a labeled
    source strategy distribution to a shifted target opponent distribution using unlabeled paired observations.

    2. Conformal Thinking (arXiv:2602.03814, ICML 2026): dual-threshold risk control for search/reasoning under a compute
    budget (upper stop-and-accept threshold + lower preemptive-halt threshold on hopeless branches).

    3. Online Reasoning Calibration (ORCA, arXiv:2604.01170, COLM 2026): online conformal confidence recalibration under opponent/policy
    shift.

    4. Conformal Prediction-Enabled Sequence-level Policy Optimization (CSPO, OpenReview 2026): dynamically adapts sequence-level
    policy clipping bounds from online drift and tail-risk statistics.


    EXISTING CODE TO READ FIRST:

    - python/carnot/victris/caocrc_bayesianprm_ocs_9863.py (READ-ONLY passed V833 reference)

    - scripts/experiments/experiment_9863_v833_victris_caocrc_bayesianprm_ocs.py (READ-ONLY)

    - tests/python/test_victris_caocrc_bayesianprm_ocs_9863.py (READ-ONLY if present)


    TASK:

    Create ONLY new V834-owned Victris files without modifying older Victris modules:

    - openspec/capabilities/victris-cct-conformal-thinking-orca-9876/spec.md

    - python/carnot/victris/cct_conformal_thinking_orca_9876.py

    - scripts/experiments/experiment_9876_v834_victris_cct_conformal_thinking_orca.py

    - tests/python/test_victris_cct_conformal_thinking_orca_9876.py

    1. Implement CCT (2609.10737) unlabeled-pair calibration transfer controller, Conformal Thinking (2602.03814) dual-threshold
    search-budget controller, ORCA (2604.01170) online recalibration guard, and CSPO (OpenReview 2026) adaptive conformal
    clipping inside v35_exp9876 while preserving v34 lineage and 35-generation Conformal Elo tracking.

    2. Enforce ONLY the external Victris 1000 ms reply budget gate (never assert internal sub-10ms tick latency thresholds
    in tests per VALIDATION GATE POLICY).

    3. Check optional local arena-sim wheel honestly: if absent, qualify cleanly offline with verdict_class="null", heldout_matches_played=0,
    and victris_v35_ready_score=1 (never fabricate arena matches or claim live strength without heldout arena matches).

    4. Explicitly assert milestone == "2026.12.834", task_id == "exp9876-victris-cct-conformal-thinking-orca", and experiment_id
    == 9876 in owned tests.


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


    CONCRETE STEPS:

    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line before and after reading.

    2. Create openspec/capabilities/victris-cct-conformal-thinking-orca-9876/spec.md and write python/carnot/victris/cct_conformal_thinking_orca_9876.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Write scripts/experiments/experiment_9876_v834_victris_cct_conformal_thinking_orca.py and tests/python/test_victris_cct_conformal_thinking_orca_9876.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run the Victris v35 benchmark and all owned gating checks (100.0 percent coverage, ruff, format, mypy --strict, spec
    coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict),
    emitting flushed progress lines before and after each check.

    5. Run the bounded post-gate health_run (affects_gate=false), publish results/experiment_9876_v834_victris_cct_conformal_thinking_orca.json,
    and print a final flushed summary line.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.834", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9876), task_id ("exp9876-victris-cct-conformal-thinking-orca"), milestone ("2026.12.834"), run_date,
    duration_s, gate_policy ("current_milestone_only_v1"), inference_substrate ("no_model_load_victris_v35"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model ("not_applicable_no_model_load"), generated_tokens (0), verifier_is_oracle
    (false), random_seed, reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_null_victris_v35_cct_conformal_thinking_orca or complete_positive_victris_v35_cct_conformal_thinking_orca
    or complete_disqualified_victris_v35_cct_conformal_thinking_orca.

    - verdict_class: null | positive | disqualified | blocked | partial (must be null when heldout_matches_played == 0).

    - victris_v35_ready_score: integer 0/1.

    - generation_count (35), max_tick_ms, external_reply_budget_ms (1000.0), heldout_matches_played, cct_summary_2609_10737,
    conformal_thinking_summary_2602_03814, orca_summary_2604_01170, cspo_summary_openreview_2026, conformal_elo_summary, rows,
    per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9876_v834_victris_cct_conformal_thinking_orca.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9877-gsmplus-logits-a
  title: 'Exp9877: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9875 GSM-Plus Shard A (items
    0:300, 600 GPU1 forwards, 30 raw .npy pairs, full GPU telemetry & monotonic phase profiler spans)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9877_v834_gsmplus_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9874-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9875-gsmplus-cohort-authority
    artifact_field: gsmplus_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9851-prmbench-logits-a
    verdict: blocked_gate_check_failed
    addressed_by: In V832, exp9851-prmbench-logits-a (sha256:b59e5648788ede0ca63cc722a4d408e73b8175a669007d136298c1745d682cf2)
      was pre-gate blocked cleanly because Exp9849 disqualified on self-inflicted exposure rejection of Exp9843's un-evaluated
      roster. V833 Exp9862 resolves that blocker via the Authenticated Evaluated-Exposure Rule with cryptographic zero-forward
      unopened-vault proof and passing in-run cold replay.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV833 Exp9864 and Exp9866 passed cleanly under retained Exp9774's deterministic gpu1_fa_fp32_nographs_nb512\
    \ runtime (0.0 spot-check error, zero label access), while Exp9865 was disqualified in Exp9873 solely for a copy-paste\
    \ task_id typo (\"exp9865-prmbench-logits-a\" instead of \"-b\"). V833 operational retro (sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f)\
    \ also requested reusable monotonic phase spans (model_setup, forward_pass, output_persistence, validation, orchestration),\
    \ explicit GPU telemetry availability/utilization samples on every compute-bound span, and explicit loaded-model identity\
    \ + concurrent_model_count=1 + runner_selection=\"single_gpu_leased_gpu1\".\nExp9875 seals 900 unexposed unique-seed-question\
    \ qintongli/GSM-Plus items (<=512 tokens both arms) split into 3 balanced 300-item shards. This task collects Shard A\
    \ (items 0:300) using frozen unsloth/Qwen3.8-27B-GGUF (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 with zero generated tokens (model_load_no_generation).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prmbench_logits_a_9864.py\
    \ (READ-ONLY passed V833 reference; NEVER copy its task_id \u2014 set exact task_id=\"exp9877-gsmplus-logits-a\")\n- scripts/experiments/experiment_9864_v833_prmbench_logits_a.py\
    \ (READ-ONLY)\n- python/carnot/reporting/gsmplus_cohort_authority_9875.py (READ-ONLY V834 cohort authority)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (READ-ONLY retained GPU1 runtime, sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\nTASK:\n\
    Create ONLY new V834-owned Shard A files without modifying older modules:\n- openspec/capabilities/gsmplus-logits-a-9877/spec.md\n\
    - python/carnot/reporting/gsmplus_logits_a_9877.py\n- scripts/experiments/experiment_9877_v834_gsmplus_logits_a.py\n-\
    \ tests/python/test_gsmplus_logits_a_9877.py\n1. Authenticate Exp9874 retained Exp9774 runtime config (gpu1_fa_fp32_nographs_nb512,\
    \ CUDA_VISIBLE_DEVICES=1, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, n_batch=512,\
    \ L_pad=512) and Exp9875 public_roster.json ONLY (strictly zero access to evaluator_labels.json; assert label_access_count\
    \ == 0).\n2. Acquire exclusive GpuLease on GPU1 and run deterministic dual-pass teacher-forced forward passes (conditional\
    \ + unconditional, generated_tokens=0, total 600 live forwards) across all 300 items in Shard A (0:300). Archive 30 deterministic\
    \ raw dual-pass .npy logit pairs with SHA256 hashes and run a deterministic repeat spot check proving spot_check_max_abs_logit_error\
    \ == 0.0.\n3. Per V833 retro: record monotonic disjoint phase_timings_s covering model_setup, forward_pass, output_persistence,\
    \ validation, and orchestration; attach GPU telemetry samples (status=\"measured\" or explicit \"unavailable\", utilization_gpu_pct,\
    \ used_mb, free_mb, power_w, temperature_c); record concurrent_model_count=1 and runner_selection=\"single_gpu_leased_gpu1\"\
    .\n4. Compute all localized contrastive energy, raw energy, probability/length, and PACR step-confidence-slope per-item\
    \ features in float64 strictly from logits (zero labels). Emit a flushed progress line every 25 items (~30-40s) inside\
    \ the GPU loop.\n5. Explicitly assert milestone == \"2026.12.834\", task_id == \"exp9877-gsmplus-logits-a\", and experiment_id\
    \ == 9877 in owned tests before publication.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING\
    \ CODE TO READ FIRST files and emit a flushed progress line before and after reading.\n2. Create openspec/capabilities/gsmplus-logits-a-9877/spec.md\
    \ and write python/carnot/reporting/gsmplus_logits_a_9877.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9877_v834_gsmplus_logits_a.py and tests/python/test_gsmplus_logits_a_9877.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests (CPU-safe mocked/fixture\
    \ paths + explicit milestone/task_id/experiment_id assertions) with 100.0 percent statement coverage, ruff, format, mypy\
    \ --strict, and spec coverage BEFORE GPU collection, printing flushed progress lines before and after each check.\n5.\
    \ Execute live GPU1 Shard A collection (printing a flushed progress line before model load, after model load, every 25\
    \ items, and after spot-check verification), run outside-checkout cold replay, adversarial_verify --json (max_severity==0),\
    \ verdict_row_consistency_lint --strict, and bounded post-gate health_run (affects_gate=false), then publish results/experiment_9877_v834_gsmplus_logits_a.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.834\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9877), task_id\
    \ (\"exp9877-gsmplus-logits-a\"), milestone (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation\"), inference_substrate_class (\"model_load_no_generation\"\
    ), MODEL_SPECS ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (pinned Qwen3.8-27B GGUF dict), generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, runner_selection (\"single_gpu_leased_gpu1\"\
    ), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v834_gsmplus_logits_a\
    \ or complete_disqualified_v834_gsmplus_logits_a.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - gsmplus_logits_a_ready_score: integer 0/1.\n- shard_id (\"A\"), item_range (\"0:300\"), item_count (300), total_live_forwards\
    \ (600), raw_pair_count (30), spot_check_max_abs_logit_error (0.0), label_access_count (0), evaluator_vault_opened (false),\
    \ shard_features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && CUDA_VISIBLE_DEVICES=1\
    \ JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9877_v834_gsmplus_logits_a.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9878-gsmplus-logits-b
  title: 'Exp9878: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9875 GSM-Plus Shard B (items
    300:600, 600 GPU1 forwards, 30 raw .npy pairs, full GPU telemetry & monotonic phase profiler spans)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9878_v834_gsmplus_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9874-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9875-gsmplus-cohort-authority
    artifact_field: gsmplus_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9852-prmbench-logits-b
    verdict: blocked_gate_check_failed
    addressed_by: In V832, exp9852-prmbench-logits-b (sha256:5ced5446910cfd5f0670fda15f2eb32db1dc38a5396a9dea3810b646fd20c22d)
      was pre-gate blocked cleanly because Exp9849 disqualified on self-inflicted exposure rejection of Exp9843's un-evaluated
      roster. V833 Exp9862 resolves that blocker via the Authenticated Evaluated-Exposure Rule with cryptographic zero-forward
      unopened-vault proof and passing in-run cold replay.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV833 Exp9864 and Exp9866 passed cleanly under retained Exp9774's deterministic gpu1_fa_fp32_nographs_nb512\
    \ runtime (0.0 spot-check error, zero label access), while Exp9865 was disqualified in Exp9873 solely for a copy-paste\
    \ task_id typo (\"exp9865-prmbench-logits-a\" instead of \"-b\"). V833 operational retro (sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f)\
    \ also requested reusable monotonic phase spans (model_setup, forward_pass, output_persistence, validation, orchestration),\
    \ explicit GPU telemetry availability/utilization samples on every compute-bound span, and explicit loaded-model identity\
    \ + concurrent_model_count=1 + runner_selection=\"single_gpu_leased_gpu1\".\nExp9875 seals 900 unexposed unique-seed-question\
    \ qintongli/GSM-Plus items (<=512 tokens both arms) split into 3 balanced 300-item shards. This task collects Shard B\
    \ (items 300:600) using frozen unsloth/Qwen3.8-27B-GGUF (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 with zero generated tokens (model_load_no_generation).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prmbench_logits_a_9864.py\
    \ (READ-ONLY passed V833 reference; NEVER copy its task_id \u2014 set exact task_id=\"exp9878-gsmplus-logits-b\")\n- scripts/experiments/experiment_9864_v833_prmbench_logits_a.py\
    \ (READ-ONLY)\n- python/carnot/reporting/gsmplus_cohort_authority_9875.py (READ-ONLY V834 cohort authority)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (READ-ONLY retained GPU1 runtime, sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\nTASK:\n\
    Create ONLY new V834-owned Shard B files without modifying older modules:\n- openspec/capabilities/gsmplus-logits-b-9878/spec.md\n\
    - python/carnot/reporting/gsmplus_logits_b_9878.py\n- scripts/experiments/experiment_9878_v834_gsmplus_logits_b.py\n-\
    \ tests/python/test_gsmplus_logits_b_9878.py\n1. Authenticate Exp9874 retained Exp9774 runtime config (gpu1_fa_fp32_nographs_nb512,\
    \ CUDA_VISIBLE_DEVICES=1, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, n_batch=512,\
    \ L_pad=512) and Exp9875 public_roster.json ONLY (strictly zero access to evaluator_labels.json; assert label_access_count\
    \ == 0).\n2. Acquire exclusive GpuLease on GPU1 and run deterministic dual-pass teacher-forced forward passes (conditional\
    \ + unconditional, generated_tokens=0, total 600 live forwards) across all 300 items in Shard B (300:600). Archive 30\
    \ deterministic raw dual-pass .npy logit pairs with SHA256 hashes and run a deterministic repeat spot check proving spot_check_max_abs_logit_error\
    \ == 0.0.\n3. Per V833 retro: record monotonic disjoint phase_timings_s covering model_setup, forward_pass, output_persistence,\
    \ validation, and orchestration; attach GPU telemetry samples (status=\"measured\" or explicit \"unavailable\", utilization_gpu_pct,\
    \ used_mb, free_mb, power_w, temperature_c); record concurrent_model_count=1 and runner_selection=\"single_gpu_leased_gpu1\"\
    .\n4. Compute all localized contrastive energy, raw energy, probability/length, and PACR step-confidence-slope per-item\
    \ features in float64 strictly from logits (zero labels). Emit a flushed progress line every 25 items (~30-40s) inside\
    \ the GPU loop.\n5. Explicitly assert milestone == \"2026.12.834\", task_id == \"exp9878-gsmplus-logits-b\", and experiment_id\
    \ == 9878 in owned tests before publication.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING\
    \ CODE TO READ FIRST files and emit a flushed progress line before and after reading.\n2. Create openspec/capabilities/gsmplus-logits-b-9878/spec.md\
    \ and write python/carnot/reporting/gsmplus_logits_b_9878.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9878_v834_gsmplus_logits_b.py and tests/python/test_gsmplus_logits_b_9878.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests (CPU-safe mocked/fixture\
    \ paths + explicit milestone/task_id/experiment_id assertions) with 100.0 percent statement coverage, ruff, format, mypy\
    \ --strict, and spec coverage BEFORE GPU collection, printing flushed progress lines before and after each check.\n5.\
    \ Execute live GPU1 Shard B collection (printing a flushed progress line before model load, after model load, every 25\
    \ items, and after spot-check verification), run outside-checkout cold replay, adversarial_verify --json (max_severity==0),\
    \ verdict_row_consistency_lint --strict, and bounded post-gate health_run (affects_gate=false), then publish results/experiment_9878_v834_gsmplus_logits_b.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.834\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9878), task_id\
    \ (\"exp9878-gsmplus-logits-b\"), milestone (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation\"), inference_substrate_class (\"model_load_no_generation\"\
    ), MODEL_SPECS ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (pinned Qwen3.8-27B GGUF dict), generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, runner_selection (\"single_gpu_leased_gpu1\"\
    ), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v834_gsmplus_logits_b\
    \ or complete_disqualified_v834_gsmplus_logits_b.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - gsmplus_logits_b_ready_score: integer 0/1.\n- shard_id (\"B\"), item_range (\"300:600\"), item_count (300), total_live_forwards\
    \ (600), raw_pair_count (30), spot_check_max_abs_logit_error (0.0), label_access_count (0), evaluator_vault_opened (false),\
    \ shard_features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && CUDA_VISIBLE_DEVICES=1\
    \ JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9878_v834_gsmplus_logits_b.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9879-gsmplus-logits-c
  title: 'Exp9879: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for Exp9875 GSM-Plus Shard C (items
    600:900, 600 GPU1 forwards, 30 raw .npy pairs, full GPU telemetry & monotonic phase profiler spans)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9879_v834_gsmplus_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9874-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9875-gsmplus-cohort-authority
    artifact_field: gsmplus_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9853-prmbench-logits-c
    verdict: blocked_gate_check_failed
    addressed_by: In V832, exp9853-prmbench-logits-c (sha256:ced009e5e80c5bcd1cb9e203122be984575ae33504d44121c54e955247a13730)
      was pre-gate blocked cleanly because Exp9849 disqualified on self-inflicted exposure rejection of Exp9843's un-evaluated
      roster. V833 Exp9862 resolves that blocker via the Authenticated Evaluated-Exposure Rule with cryptographic zero-forward
      unopened-vault proof and passing in-run cold replay.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nV833 Exp9864 and Exp9866 passed cleanly under retained Exp9774's deterministic gpu1_fa_fp32_nographs_nb512\
    \ runtime (0.0 spot-check error, zero label access), while Exp9865 was disqualified in Exp9873 solely for a copy-paste\
    \ task_id typo (\"exp9865-prmbench-logits-a\" instead of \"-b\"). V833 operational retro (sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f)\
    \ also requested reusable monotonic phase spans (model_setup, forward_pass, output_persistence, validation, orchestration),\
    \ explicit GPU telemetry availability/utilization samples on every compute-bound span, and explicit loaded-model identity\
    \ + concurrent_model_count=1 + runner_selection=\"single_gpu_leased_gpu1\".\nExp9875 seals 900 unexposed unique-seed-question\
    \ qintongli/GSM-Plus items (<=512 tokens both arms) split into 3 balanced 300-item shards. This task collects Shard C\
    \ (items 600:900) using frozen unsloth/Qwen3.8-27B-GGUF (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 with zero generated tokens (model_load_no_generation).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prmbench_logits_c_9866.py\
    \ (READ-ONLY passed V833 reference; NEVER copy its task_id \u2014 set exact task_id=\"exp9879-gsmplus-logits-c\")\n- scripts/experiments/experiment_9866_v833_prmbench_logits_c.py\
    \ (READ-ONLY)\n- python/carnot/reporting/gsmplus_cohort_authority_9875.py (READ-ONLY V834 cohort authority)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (READ-ONLY retained GPU1 runtime, sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\nTASK:\n\
    Create ONLY new V834-owned Shard C files without modifying older modules:\n- openspec/capabilities/gsmplus-logits-c-9879/spec.md\n\
    - python/carnot/reporting/gsmplus_logits_c_9879.py\n- scripts/experiments/experiment_9879_v834_gsmplus_logits_c.py\n-\
    \ tests/python/test_gsmplus_logits_c_9879.py\n1. Authenticate Exp9874 retained Exp9774 runtime config (gpu1_fa_fp32_nographs_nb512,\
    \ CUDA_VISIBLE_DEVICES=1, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, n_batch=512,\
    \ L_pad=512) and Exp9875 public_roster.json ONLY (strictly zero access to evaluator_labels.json; assert label_access_count\
    \ == 0).\n2. Acquire exclusive GpuLease on GPU1 and run deterministic dual-pass teacher-forced forward passes (conditional\
    \ + unconditional, generated_tokens=0, total 600 live forwards) across all 300 items in Shard C (600:900). Archive 30\
    \ deterministic raw dual-pass .npy logit pairs with SHA256 hashes and run a deterministic repeat spot check proving spot_check_max_abs_logit_error\
    \ == 0.0.\n3. Per V833 retro: record monotonic disjoint phase_timings_s covering model_setup, forward_pass, output_persistence,\
    \ validation, and orchestration; attach GPU telemetry samples (status=\"measured\" or explicit \"unavailable\", utilization_gpu_pct,\
    \ used_mb, free_mb, power_w, temperature_c); record concurrent_model_count=1 and runner_selection=\"single_gpu_leased_gpu1\"\
    .\n4. Compute all localized contrastive energy, raw energy, probability/length, and PACR step-confidence-slope per-item\
    \ features in float64 strictly from logits (zero labels). Emit a flushed progress line every 25 items (~30-40s) inside\
    \ the GPU loop.\n5. Explicitly assert milestone == \"2026.12.834\", task_id == \"exp9879-gsmplus-logits-c\", and experiment_id\
    \ == 9879 in owned tests before publication.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING\
    \ CODE TO READ FIRST files and emit a flushed progress line before and after reading.\n2. Create openspec/capabilities/gsmplus-logits-c-9879/spec.md\
    \ and write python/carnot/reporting/gsmplus_logits_c_9879.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n3. Write scripts/experiments/experiment_9879_v834_gsmplus_logits_c.py and tests/python/test_gsmplus_logits_c_9879.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run owned unit tests (CPU-safe mocked/fixture\
    \ paths + explicit milestone/task_id/experiment_id assertions) with 100.0 percent statement coverage, ruff, format, mypy\
    \ --strict, and spec coverage BEFORE GPU collection, printing flushed progress lines before and after each check.\n5.\
    \ Execute live GPU1 Shard C collection (printing a flushed progress line before model load, after model load, every 25\
    \ items, and after spot-check verification), run outside-checkout cold replay, adversarial_verify --json (max_severity==0),\
    \ verdict_row_consistency_lint --strict, and bounded post-gate health_run (affects_gate=false), then publish results/experiment_9879_v834_gsmplus_logits_c.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.834\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9879), task_id\
    \ (\"exp9879-gsmplus-logits-c\"), milestone (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation\"), inference_substrate_class (\"model_load_no_generation\"\
    ), MODEL_SPECS ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (pinned Qwen3.8-27B GGUF dict), generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed, reproducibility_checksum, methodology, runner_identity, runner_selection (\"single_gpu_leased_gpu1\"\
    ), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v834_gsmplus_logits_c\
    \ or complete_disqualified_v834_gsmplus_logits_c.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - gsmplus_logits_c_ready_score: integer 0/1.\n- shard_id (\"C\"), item_range (\"600:900\"), item_count (300), total_live_forwards\
    \ (600), raw_pair_count (30), spot_check_max_abs_logit_error (0.0), label_access_count (0), evaluator_vault_opened (false),\
    \ shard_features_reference, raw_pairs_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary,\
    \ preconditions_checked, sample_size_budget, current_work_receipts.\n\nRun command: cd {project_root} && CUDA_VISIBLE_DEVICES=1\
    \ JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9879_v834_gsmplus_logits_c.py --date {date}. Do\
    \ NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9880-gsmplus-admission
  title: 'Exp9880: Admit all 900 unexposed GSM-Plus dual-pass items from Shards A/B/C (Exp9877+Exp9878+Exp9879), cold-recompute
    all 90 archived raw .npy logit pairs in float64 (diff<=1e-12), verify PACR/CoLD diagnostic features, and publish unified
    static (TRAIN450/CAL150/TEST300) and online (STREAM450) views without opening labels'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9880_v834_gsmplus_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9875-gsmplus-cohort-authority
    artifact_field: gsmplus_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp9877-gsmplus-logits-a
    artifact_field: gsmplus_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9878-gsmplus-logits-b
    artifact_field: gsmplus_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9879-gsmplus-logits-c
    artifact_field: gsmplus_logits_c_ready_score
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
  prompt: 'CONTEXT:

    Exp9877, Exp9878, and Exp9879 collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for all 900 unexposed
    unique-seed-question qintongli/GSM-Plus items (300 items and 30 raw .npy pairs per shard; 90 raw pairs total).

    This task authenticates all three shards, cold-recomputes all 90 archived raw .npy pairs in float64 (proving max_abs_recompute_diff
    <= 1e-12), verifies zero label access (label_access_count == 0), validates PACR ascending-confidence-slope and CoLD length-ratio
    diagnostic feature schemas, and seals unified static (TRAIN450/CAL150/TEST300) and online (STREAM450 = 15 causal delayed
    blocks of 30 items) feature views for Phase 3.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/prmbench_admission_9867.py (READ-ONLY passed V833 reference)

    - scripts/experiments/experiment_9867_v833_prmbench_admission.py (READ-ONLY)

    - python/carnot/reporting/fever_admission_9836.py (READ-ONLY passed 900-item reference if present)


    TASK:

    Create ONLY new V834-owned admission files without modifying older modules:

    - openspec/capabilities/gsmplus-admission-9880/spec.md

    - python/carnot/reporting/gsmplus_admission_9880.py

    - scripts/experiments/experiment_9880_v834_gsmplus_admission.py

    - tests/python/test_gsmplus_admission_9880.py

    1. Authenticate Exp9875 public_roster.json and Exp9877/Exp9878/Exp9879 shard outputs (checking exact milestone=="2026.12.834"
    and exact task_id on every shard!). Keep evaluator_labels.json strictly unopened (label_access_count == 0).

    2. Merge all 900 unique-seed-question items cleanly (zero duplicates, zero missing items, exact split assignment TRAIN450/CAL150/TEST300
    and 5 perturbation types).

    3. Independently cold-recompute all 90 archived raw dual-pass .npy logit pairs in float64 and prove max_abs_recompute_diff
    <= 1e-12 across every energy, probability, length, and PACR/CoLD diagnostic feature.

    4. Publish hashed unified static_view.json (TRAIN450/CAL150/TEST300) and online_stream_view.json (STREAM450 = 15 causal
    delayed blocks of 30) with zero labels.

    5. Explicitly assert milestone == "2026.12.834", task_id == "exp9880-gsmplus-admission", and experiment_id == 9880 in
    owned tests.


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


    CONCRETE STEPS:

    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line before and after reading.

    2. Create openspec/capabilities/gsmplus-admission-9880/spec.md and write python/carnot/reporting/gsmplus_admission_9880.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Write scripts/experiments/experiment_9880_v834_gsmplus_admission.py and tests/python/test_gsmplus_admission_9880.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run the 900-item admission and 90-pair cold recompute (emitting flushed progress lines every 15 raw pairs), then run
    all owned gating checks (100.0 percent coverage, ruff, format, mypy --strict, spec coverage, AST importer check, cold
    replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict).

    5. Run bounded post-gate health_run (affects_gate=false), publish results/experiment_9880_v834_gsmplus_admission.json,
    and print a final flushed summary line.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.834", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9880), task_id ("exp9880-gsmplus-admission"), milestone ("2026.12.834"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("no_model_load_v834_gsmplus_admission"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model (pinned tokenizer-only/upstream GGUF provenance dict with inference_invoked=false),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9880), reproducibility_checksum, methodology, runner_identity,
    phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_positive_v834_gsmplus_admission or complete_disqualified_v834_gsmplus_admission.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - gsmplus_admission_ready_score: integer 0/1.

    - item_count (900), raw_pair_count (90), max_abs_recompute_diff (<=1e-12), label_access_count (0), evaluator_vault_opened
    (false), static_view_reference, online_stream_view_reference, pacr_cold_schema_verified (true), rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9880_v834_gsmplus_admission.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9881-gsmplus-prospective-energy
  title: 'Exp9881: Fit and seal 14 prospective calibrated GSM-Plus static & 5-source transfer heads (TRAIN450/CAL150, PRMBench/FEVER/QA/dialogue/general->gsmplus)
    with Lane A (SAFER/SCoRE/SCRC) and Lane B (Zero-Leakage Pure-CAL150 Minimum-Support OOF-Quantile FST-CP + 2610.35821 e-Closure)
    strictly before TEST300 access'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9881_v834_gsmplus_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9880-gsmplus-admission
    artifact_field: gsmplus_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9874-contract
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
  prompt: "CONTEXT:\nThis task fulfills CLAUDE.md's Energy-Based Calibrated-Decision Training Floor on the newly admitted\
    \ 900-item unexposed qintongli/GSM-Plus cohort (Exp9880) without touching frozen Qwen3.8-27B weights or opening TEST300\
    \ labels.\nIn V833 Exp9868/Exp9870, localized_contrastive_energy beat probability_length_rich on Brier (+0.0191 CI95 [+0.0045,\
    \ +0.0335]) on PRMBench_Preview, but Pure-CAL100 OOF-Quantile FST-CP halted on step 1 because starting at q=0.10 (n_acc=9\
    \ on CAL100) is mathematically impossible for Clopper-Pearson at alpha=0.10, delta=0.05 (which requires n_min = ceil(ln(0.05)/ln(0.90))\
    \ = 29 even with 0 errors!). Meanwhile, Pure-CAL100 e-Closure (2610.35821, controlling marginal wrong-submission loss\
    \ E[y*1(accept)] <= alpha) certified all three targets (alpha=0.1, 0.2, 0.4) with localized_contrastive_energy beating\
    \ probability_length_rich on empirical error at every alpha.\nV834 resolves that support cliff cleanly on N_cal=150 (CAL150)\
    \ using Minimum-Support OOF-Quantile FST-CP: for each target alpha in (0.1, 0.2, 0.4), compute the exact mathematical\
    \ floor n_min(alpha, delta=0.05) = ceil(ln(0.05)/ln(1-alpha)) and start the TRAIN450 5-fold OOF quantile ladder strictly\
    \ at q_start(alpha) = max(0.25, ceil((n_min + 5) / 150) rounded up to 0.05) (zero CAL150 leakage!). Pair it with Pure-CAL150\
    \ e-Closure (2610.35821) for marginal wrong-submission risk control and Conformal Thinking (2602.03814) dual-threshold\
    \ diagnostic summaries.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prmbench_prospective_energy_9868.py\
    \ (READ-ONLY passed V833 reference)\n- scripts/experiments/experiment_9868_v833_prmbench_prospective_energy.py (READ-ONLY)\n\
    - python/carnot/reporting/gsmplus_admission_9880.py (READ-ONLY V834 admission)\n\nTASK:\nCreate ONLY new V834-owned prospective\
    \ head files without modifying older modules:\n- openspec/capabilities/gsmplus-prospective-energy-9881/spec.md\n- python/carnot/reporting/gsmplus_prospective_energy_9881.py\n\
    - scripts/experiments/experiment_9881_v834_gsmplus_prospective_energy.py\n- tests/python/test_gsmplus_prospective_energy_9881.py\n\
    1. Authenticate Exp9880 static_view.json and all five retained frozen source head authorities from Exp9874 (Exp9868 PRMBench,\
    \ Exp9838 FEVER, Exp9825 QA, Exp9812 dialogue, Exp9799 general). Access ONLY TRAIN450 and CAL150 labels from Exp9875's\
    \ vault; assert test300_labels_accessed == false and test300_label_access_count == 0.\n2. Fit and seal 14 prospective\
    \ calibrated arms strictly on TRAIN450/CAL150:\n   - 8 GSM-Plus-trained arms: localized_contrastive_energy (primary),\
    \ probability_length_rich (fair matched control), combined_rich, kan_tsl_energy (anchored by 2503.01195 & KAEM 2506.14167),\
    \ svgp_kan_energy, legacy_raw_energy, length_only (CoLD sanity control), energy_donor (null sanity control).\n   - 6 zero-shot\
    \ 5-source transfer arms: frozen_prmbench_localized_transfer, frozen_prmbench_combined_transfer, frozen_fever_localized_transfer,\
    \ frozen_qa_localized_transfer, frozen_dialogue_localized_transfer, frozen_general_localized_transfer.\n3. Compute and\
    \ seal BOTH certification lanes strictly before TEST300 access:\n   - Lane A (CAL150 calibrated): SAFER Clopper-Pearson\
    \ (Bonferroni-101), SCoRE betting e-value (2603.24704), and Hoeffding SCRC (2512.12844) across alpha in (0.1, 0.2, 0.4).\n\
    \   - Lane B (Zero-Leakage Pure-CAL150): 5-fold OOF temperature selection strictly inside TRAIN450 (zero CAL150 touch\
    \ prior to certification) + Minimum-Support OOF-Quantile FST-CP (2609.37493 / CARE 2606.08969, starting at n_min(alpha,\
    \ 0.05) -> q_start(alpha) strictly from TRAIN450 OOF) for conditional accepted risk P(error | accept) <= alpha, PLUS Pure-CAL150\
    \ Bai & Ramdas e-Closure (2610.35821) for marginal wrong-submission loss E[y*1(accept)] <= alpha, PLUS Conformal Thinking\
    \ (2602.03814) dual-threshold diagnostic summary.\n4. Seal fitted_heads.json, full_predictions.json (all 900 items for\
    \ Rust parity), and test_predictions_seal.json (SHA256-sealed TEST300 predictions). Explicitly assert milestone == \"\
    2026.12.834\", task_id == \"exp9881-gsmplus-prospective-energy\", and experiment_id == 9881 in owned tests.\n\nVALIDATION\
    \ GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting instruction in this task, in a prior\
    \ milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score,\
    \ depend only on checks of the code that this milestone creates or changes. Those checks include every existing test that\
    \ imports a changed module. If there is nothing to check, or a check did not run, the gate fails.\n2. Older milestone\
    \ tests (direct consumer shards, historical shards, repository-wide suites) are a repository health run. Run it after\
    \ the gating checks, with a time limit. The artifact field health_run is required: record what ran, and every failure\
    \ and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test\
    \ duration, shard duration) is a reported measurement. It is never part of pass or fail, and new tests do not assert it.\
    \ Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts and artifact fabrication\
    \ checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports\
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line\
    \ before and after reading.\n2. Create openspec/capabilities/gsmplus-prospective-energy-9881/spec.md and write python/carnot/reporting/gsmplus_prospective_energy_9881.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Write scripts/experiments/experiment_9881_v834_gsmplus_prospective_energy.py\
    \ and tests/python/test_gsmplus_prospective_energy_9881.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n4. Fit all 14 arms, run Lane A and Lane B Pure-CAL150 certifications, and seal TEST300 predictions (printing\
    \ flushed progress lines per arm and lane).\n5. Run all owned gating checks (100.0 percent coverage, ruff, format, mypy\
    \ --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict) and bounded post-gate health_run (affects_gate=false), then publish results/experiment_9881_v834_gsmplus_prospective_energy.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.834\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9881), task_id\
    \ (\"exp9881-gsmplus-prospective-energy\"), milestone (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v834_gsmplus_prospective_energy\"), inference_substrate_class (\"no_model_load\"\
    ), MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9881), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v834_gsmplus_prospective_static or complete_disqualified_v834_gsmplus_prospective_static.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- gsmplus_static_predictions_ready_score: integer\
    \ 0/1.\n- arm_count (14), primary_arm (\"localized_contrastive_energy\"), test300_labels_accessed (false), test300_label_access_count\
    \ (0), cal150_touched_before_pure_cert (false), fitted_heads_reference, full_prediction_reference, test_prediction_reference,\
    \ prediction_seal_reference, safer_clopper_pearson_cal150_summary, score_evalue_cal150_summary, scrc_hoeffding_cal150_summary,\
    \ pure_cal150_oof_temperatures, pure_cal150_min_support_oof_fst_cp_summary, pure_cal150_eclosure_summary_2610_35821, conformal_thinking_dual_threshold_summary_2602_03814,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\
    \nRun command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9881_v834_gsmplus_prospective_energy.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9882-gsmplus-shifted-self-learning
  title: 'Exp9882: Run math-to-math shifted FR-11 continuous self-learning (V833 PRMBench_Preview prior -> GSM-Plus STREAM450,
    15 delayed blocks of 30, full-vector adaptive_kan_tsl_refit) with real E2E-020 exit-73 crash recovery and non-interfering
    V834 (CCT/Conformal-Thinking/ORCA/CSPO/PACR) + V833-V825 shadows'
  phase: 3
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9882_v834_gsmplus_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9880-gsmplus-admission
    artifact_field: gsmplus_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9874-contract
    artifact_field: v833_prmbench_heads_retained_score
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
  prompt: 'CONTEXT:

    V833 Exp9869/Exp9870 showed cross-domain shifted FR-11 self-learning (FEVER -> PRMBench) jumped from 0.7868 to 0.9122
    AUROC (+12.54pp CI95 [+0.0642, +0.1902]) and full-vector adaptive_kan_tsl_refit beat legacy 1D by +12.63pp AUROC (+0.0733
    Brier).

    This task tests math-to-math continuous self-learning under distribution shift: starting from the retained V833 PRMBench_Preview
    frozen prior (Exp9868 fitted_heads sha256:56beb38035c0ed65e823648251adc744283f1b1eb7800f1d28ffad793d61df24), adapt causally
    across 15 delayed blocks of 30 items on GSM-Plus STREAM450 (Exp9880 online_stream_view.json) strictly before TEST300 access,
    with local helper isolation (never importing Exp9881 static code so both zero-importer gates stay green!), real fresh-subprocess
    E2E-020 exit-73 crash recovery (0.0 resume diff), and non-interfering V834 (CCT 2609.10737, Conformal Thinking 2602.03814,
    ORCA 2604.01170, CSPO, PACR) + V833-V825 diagnostic shadows.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/prmbench_shifted_self_learning_9869.py (READ-ONLY passed V833 reference)

    - scripts/experiments/experiment_9869_v833_prmbench_shifted_self_learning.py (READ-ONLY)

    - python/carnot/reporting/gsmplus_admission_9880.py (READ-ONLY V834 admission)


    TASK:

    Create ONLY new V834-owned online self-learning files without modifying older modules or importing Exp9881:

    - openspec/capabilities/gsmplus-shifted-self-learning-9882/spec.md

    - python/carnot/reporting/gsmplus_shifted_self_learning_9882.py

    - scripts/experiments/experiment_9882_v834_gsmplus_shifted_self_learning.py

    - tests/python/test_gsmplus_shifted_self_learning_9882.py

    1. Own local cohort validation and decision mapping helpers so this module NEVER imports gsmplus_prospective_energy_9881.py.
    Assert test300_labels_accessed == false and test300_label_access_count == 0.

    2. Run causal delayed-block online adaptation across 15 blocks of 30 items (STREAM450) from the retained V833 PRMBench
    prior across all 6 online arms: adaptive_localized_energy (primary), adaptive_probability_length_rich (matched online
    control), adaptive_kan_tsl_refit (full-vector spline refit), legacy_1d_adaptive_kan_tsl, adaptive_scale_bias, and frozen_prmbench_prior.

    3. Execute a real fresh-subprocess E2E-020 exit-73 mid-stream crash and checkpoint resume, proving max_abs_resume_diff
    == 0.0.

    4. Record non-interfering diagnostic shadows for V834 (CCT 2609.10737 unlabeled-pair calibration transfer, Conformal Thinking
    2602.03814 dual-threshold, ORCA 2604.01170 online calibration, CSPO OpenReview 2026 adaptive clipping, PACR step-slope)
    plus carried V833-V825 shadows (CA-OCRC, BayesianPRM, OCS, e-Closure, CAEA, LACI 2611.37953).

    5. Seal TEST300 online predictions (SHA256-sealed before any TEST300 label access). Explicitly assert milestone == "2026.12.834",
    task_id == "exp9882-gsmplus-shifted-self-learning", and experiment_id == 9882 in owned tests.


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


    CONCRETE STEPS:

    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line before and after reading.

    2. Create openspec/capabilities/gsmplus-shifted-self-learning-9882/spec.md and write python/carnot/reporting/gsmplus_shifted_self_learning_9882.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Write scripts/experiments/experiment_9882_v834_gsmplus_shifted_self_learning.py and tests/python/test_gsmplus_shifted_self_learning_9882.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run STREAM450 causal adaptation (printing flushed progress lines per block), real E2E-020 exit-73 crash-resume verification,
    and seal TEST300 predictions.

    5. Run all owned gating checks (100.0 percent coverage, ruff, format, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) and bounded post-gate health_run
    (affects_gate=false), then publish results/experiment_9882_v834_gsmplus_shifted_self_learning.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.834", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9882), task_id ("exp9882-gsmplus-shifted-self-learning"), milestone ("2026.12.834"), run_date, duration_s,
    gate_policy ("current_milestone_only_v1"), inference_substrate ("no_model_load_v834_gsmplus_shifted_self_learning"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9882), reproducibility_checksum, methodology, runner_identity,
    phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_null_v834_gsmplus_shifted_learning or complete_positive_v834_gsmplus_shifted_learning or complete_disqualified_v834_gsmplus_shifted_learning.

    - verdict_class: null | positive | disqualified | blocked | partial.

    - gsmplus_online_predictions_ready_score: integer 0/1.

    - stream_block_count (15), stream_item_count (450), test300_labels_accessed (false), test300_label_access_count (0), e2e020_exit73_resume_verified
    (true), e2e020_max_abs_resume_diff (0.0), online_prediction_seal_reference, test_prediction_reference, v834_shadow_summaries,
    carried_shadow_summaries, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,
    current_work_receipts.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9882_v834_gsmplus_shifted_self_learning.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9883-gsmplus-decision-audit
  title: 'Exp9883: Authenticate Exp9881/Exp9882 seals, open Exp9875 GSM-Plus TEST300 labels once (N=300, 10,000 paired bootstrap
    draws, seed=9875), audit GAP-ORACLE-DISTINCT, Minimum-Support Pure-CAL150 OOF-Quantile FST-CP + 2610.35821 e-Closure vs
    SAFER/SCoRE/SCRC, 5-source transfer, shifted self-learning, 5 perturbation types, and CoLD/PACR slices'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9883_v834_gsmplus_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9880-gsmplus-admission
    artifact_field: gsmplus_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9881-gsmplus-prospective-energy
    artifact_field: gsmplus_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9882-gsmplus-shifted-self-learning
    artifact_field: gsmplus_online_predictions_ready_score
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
  prompt: "CONTEXT:\nExp9881 sealed all 14 static/5-source-transfer TEST300 predictions and Lane A + Lane B (Minimum-Support\
    \ Pure-CAL150 OOF-Quantile FST-CP + 2610.35821 e-Closure) certification thresholds, and Exp9882 sealed all 6 online math-to-math\
    \ shifted self-learning (PRMBench -> GSM-Plus) TEST300 predictions \u2014 all strictly before TEST300 label access.\n\
    This task authenticates BOTH seals via monotonic timestamp ordering BEFORE opening Exp9875's GSM-Plus TEST300 vault once\
    \ (N=300, 150 correct / 150 adversarial perturbed wrong, 10,000 shared paired bootstrap draws, seed=9875, tail=0.025).\n\
    It evaluates the central scientific questions of V834 with complete honesty (null is a valid finding; never tune on TEST300):\n\
    1. Does dual-pass localized_contrastive_energy beat fair probability_length_rich (CI95 excluding 0 on AUROC and Brier)\
    \ on adversarial mathematical perturbations where wrong solutions are fluent seed derivations (GAP-ORACLE-DISTINCT)?\n\
    2. Does Minimum-Support Pure-CAL150 OOF-Quantile FST-CP (n_min floor on N_cal=150) break the alpha=0.10 conditional accepted-risk\
    \ certification wall that blocked V830-V833? How does it compare against Pure-CAL150 e-Closure (2610.35821) marginal wrong-submission\
    \ loss and Lane A SAFER/SCoRE/SCRC?\n3. Does math-to-math zero-shot transfer (PRMBench -> GSM-Plus) outperform factual/dialogue/general\
    \ transfer (FEVER/QA/dialogue/general -> GSM-Plus), and does online shifted self-learning beat adaptive_probability_length_rich?\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/prmbench_decision_audit_9870.py (READ-ONLY passed V833 reference)\n\
    - scripts/experiments/experiment_9870_v833_prmbench_decision_audit.py (READ-ONLY)\n- python/carnot/reporting/fever_decision_audit_9840.py\
    \ (READ-ONLY passed N=300 reference if present)\n\nTASK:\nCreate ONLY new V834-owned audit files without modifying older\
    \ modules:\n- openspec/capabilities/gsmplus-decision-audit-9883/spec.md\n- python/carnot/reporting/gsmplus_decision_audit_9883.py\n\
    - scripts/experiments/experiment_9883_v834_gsmplus_decision_audit.py\n- tests/python/test_gsmplus_decision_audit_9883.py\n\
    1. Cryptographically authenticate Exp9880, Exp9881, and Exp9882 seals BEFORE opening Exp9875's TEST300 vault once (recording\
    \ authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns and test300_label_open_count == 1).\n2. Run\
    \ 10,000 shared paired bootstrap draws (seed=9875, tail=0.025) across all 14 static/transfer arms and all 6 online arms.\
    \ Compute honest integer operands: prospective_energy_increment_score (1 iff localized_contrastive_energy beats probability_length_rich\
    \ with CI95 strictly > 0 on AUROC and non-negative Brier plus beats legacy_raw_energy/length_only/energy_donor), pure_cal_fst_certified_alpha01_score\
    \ (1 iff Minimum-Support Pure-CAL150 OOF-Quantile FST-CP certifies alpha=0.10 with non-empty TEST300 accepts and empirical\
    \ accepted error <= 0.10), shifted_learning_signal_score (1 iff adaptive_localized_energy beats adaptive_probability_length_rich\
    \ with CI95 strictly > 0 on AUROC and Brier), and independent_generalization_score (conjunction of preregistered primary\
    \ bounds).\n3. Audit Lane A (SAFER/SCoRE/SCRC) vs Lane B (Minimum-Support Pure-CAL150 OOF-Quantile FST-CP conditional\
    \ risk vs 2610.35821 e-Closure marginal risk), 5-source transfer contrasts (PRMBench vs FEVER/QA/dialogue/general), all\
    \ 5 GSM-Plus perturbation-type slices, CoLD length-tertile debiasing slices, PACR confidence-slope diagnostic, CCT (2609.10737)\
    \ transfer-calibration diagnostic, 2606.29054 CRC feasibility, and all 300 per-unit rows.\n4. Never soften or retry an\
    \ honest null: set verdict_class=\"positive\" ONLY if independent_generalization_score == 1, otherwise verdict_class=\"\
    null\" with gsmplus_audit_complete_score=1. Explicitly assert milestone == \"2026.12.834\", task_id == \"exp9883-gsmplus-decision-audit\"\
    , and experiment_id == 9883 in owned tests.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING\
    \ CODE TO READ FIRST files and emit a flushed progress line before and after reading.\n2. Create openspec/capabilities/gsmplus-decision-audit-9883/spec.md\
    \ and write python/carnot/reporting/gsmplus_decision_audit_9883.py in chunks of <=200 lines with flushed progress messages\
    \ between tool calls.\n3. Write scripts/experiments/experiment_9883_v834_gsmplus_decision_audit.py and tests/python/test_gsmplus_decision_audit_9883.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Run the one-shot sealed TEST300 audit\
    \ (printing flushed progress lines before seal auth, after label open, every 2,500 bootstrap draws, and after slice analysis).\n\
    5. Run all owned gating checks (100.0 percent coverage, ruff, format, mypy --strict, spec coverage, AST importer check,\
    \ cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) and bounded post-gate\
    \ health_run (affects_gate=false), then publish results/experiment_9883_v834_gsmplus_decision_audit.json.\n- Emit a flushed\
    \ progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load,\
    \ inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence gap ever\
    \ approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between\
    \ tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s\
    \ hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.834\", exact task_id, and\
    \ exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Run owned pytest with 100.0 percent\
    \ statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9883), task_id\
    \ (\"exp9883-gsmplus-decision-audit\"), milestone (\"2026.12.834\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v834_gsmplus_decision_audit\"), inference_substrate_class (\"no_model_load\"),\
    \ MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9875), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v834_gsmplus_decision_audit or complete_null_v834_gsmplus_decision_audit\
    \ or complete_disqualified_v834_gsmplus_decision_audit.\n- verdict_class: positive | null | disqualified | blocked | partial.\n\
    - gsmplus_audit_complete_score: integer 0/1.\n- independent_generalization_score: integer 0/1.\n- prospective_energy_increment_score:\
    \ integer 0/1.\n- pure_cal_fst_certified_alpha01_score: integer 0/1.\n- shifted_learning_signal_score: integer 0/1.\n\
    - seals_authenticated_before_label_open (true), test300_label_open_count (1), test_sample_size (300), bootstrap_draws\
    \ (10000), static_arm_metrics, online_arm_metrics, transfer_5source_metrics, paired_bootstrap_contrasts, online_bootstrap_contrasts,\
    \ lane_a_certification_test300, pure_cal150_min_support_oof_fst_cp_test300, pure_cal150_eclosure_test300, per_perturbation_slices,\
    \ cold_length_tertile_slices, pacr_diagnostic_slice, crc_feasibility_2606_29054, scientific_limitations, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.\n\n\
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9883_v834_gsmplus_decision_audit.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9884-gsmplus-complete-cost
  title: 'Exp9884: Benchmark native flash_attn=True L_pad=512 complete-service cost on GSM-Plus across 3 fresh GPU1 processes
    (100 sealed TEST300 items, 0.0 drift, 100 percent native parity, full GPU telemetry & monotonic phase profiler spans),
    measure V834 CCT/Conformal-Thinking/ORCA/CSPO/Minimum-Support FST-CP overhead, and map 2026 HW/Rust leads'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9884_v834_gsmplus_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9874-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9881-gsmplus-prospective-energy
    artifact_field: gsmplus_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9882-gsmplus-shifted-self-learning
    artifact_field: gsmplus_online_predictions_ready_score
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
  prompt: 'CONTEXT:

    V833 Exp9871 passed cleanly (service_cost_ready_score=1, 0.0 cross-process drift, 100% parity, frozen-LLM Amdahl ceiling
    7.93x, 767.5s). V833 operational retro (sha256:3474f95a47c77059b072b8b78e13cc6f84a4455540b24e3ff6cb0b827e347c7f) flagged
    service-cost benchmarking as the #1 profiling priority and requested reusable monotonic phase spans (model_setup, forward_pass,
    output_persistence, validation, orchestration), explicit GPU telemetry availability/utilization samples attached to compute-bound
    spans, and explicit loaded-model identity + concurrent_model_count=1 + runner_selection="single_gpu_leased_gpu1".

    This task benchmarks complete native service cost on the first 100 sealed GSM-Plus TEST300 items across 3 fresh GPU1 processes
    (600 live forwards, zero generated tokens, zero label access), profiles all V834 guard/adaptation costs, and maps 2026
    external hardware and Rust solver leads with zero local hardware speedup claims.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/prmbench_complete_cost_9871.py (READ-ONLY passed V833 reference)

    - scripts/experiments/experiment_9871_v833_prmbench_complete_cost.py (READ-ONLY)

    - results/experiment_9774_v826_pad512_runtime_determinism.json (READ-ONLY retained GPU1 runtime, sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)


    TASK:

    Create ONLY new V834-owned service-cost files without modifying older modules:

    - openspec/capabilities/gsmplus-complete-cost-9884/spec.md

    - python/carnot/reporting/gsmplus_complete_cost_9884.py

    - scripts/experiments/experiment_9884_v834_gsmplus_complete_cost.py

    - tests/python/test_gsmplus_complete_cost_9884.py

    1. Authenticate retained Exp9774 runtime, Exp9881 fitted_heads.json, and Exp9882 online guard state without opening TEST300
    labels (test300_label_access_count == 0).

    2. Run 3 fresh isolated GPU1 processes (CUDA_VISIBLE_DEVICES=1 under exclusive GpuLease, generated_tokens=0) over the
    first 100 sealed GSM-Plus TEST300 items (200 forwards per process = 600 live forwards total). Prove cross_process_max_abs_diff
    == 0.0 and native_decision_parity_rate == 1.0 (within 1e-6 of Exp9881 sealed predictions).

    3. Per V833 retro: record monotonic disjoint phase_timings_s covering model_setup, forward_pass, output_persistence, validation,
    and orchestration; attach GPU telemetry samples (explicit status="measured" or "unavailable", utilization_gpu_pct, used_mb,
    free_mb, power_w, temperature_c); record concurrent_model_count=1 and runner_selection="single_gpu_leased_gpu1".

    4. Measure V834 adaptation/guard overhead (CCT 2609.10737, Conformal Thinking 2602.03814, ORCA 2604.01170, CSPO, Minimum-Support
    OOF-Quantile FST-CP, e-Closure 2610.35821), compute Amdahl ceilings (reported measurement only; never a timing pass/fail
    gate), and document 2026 external hardware/Rust leads (P-dit Probabilistic Ising Machine May 2026, 2606.25313 1M p-bit
    multi-FPGA, AndresCdo/kan-rust, dcharlot-physicalai-bmi/ferrotherm, srigas/jaxKAN, Extropic Z1/THRML, Logical Intelligence
    Kona/Aleph) with local_speedup_claim=false.

    5. Explicitly assert milestone == "2026.12.834", task_id == "exp9884-gsmplus-complete-cost", and experiment_id == 9884
    in owned tests.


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


    CONCRETE STEPS:

    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line before and after reading.

    2. Create openspec/capabilities/gsmplus-complete-cost-9884/spec.md and write python/carnot/reporting/gsmplus_complete_cost_9884.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Write scripts/experiments/experiment_9884_v834_gsmplus_complete_cost.py and tests/python/test_gsmplus_complete_cost_9884.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run CPU-safe owned tests (100.0 percent coverage), ruff, format, mypy --strict, and spec coverage BEFORE live GPU benchmarking,
    printing flushed progress lines before and after each check.

    5. Run the 3 fresh GPU1 processes (printing flushed progress lines before/after each process and every 25 items), run
    cold replay, adversarial_verify --json (max_severity==0), verdict_row_consistency_lint --strict, and bounded post-gate
    health_run (affects_gate=false), then publish results/experiment_9884_v834_gsmplus_complete_cost.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.834", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9884), task_id ("exp9884-gsmplus-complete-cost"), milestone ("2026.12.834"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"), inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model (pinned Qwen3.8-27B GGUF dict),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9884), reproducibility_checksum, methodology, runner_identity,
    runner_selection ("single_gpu_leased_gpu1"), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis,
    health_run.

    - honest_verdict: complete_positive_v834_gsmplus_complete_cost or complete_disqualified_v834_gsmplus_complete_cost.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - service_cost_ready_score: integer 0/1.

    - adaptation_cost_ready_score: integer 0/1.

    - cost_inventory_ready_score: integer 0/1.

    - process_count (3), total_live_forwards (600), cross_process_max_abs_diff (0.0), native_decision_parity_rate (1.0), test300_label_access_count
    (0), amdahl_ceiling_summary, adaptation_guard_overhead, external_hardware_operation_map, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary, preconditions_checked, sample_size_budget, current_work_receipts.


    Run command: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9884_v834_gsmplus_complete_cost.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9885-gsmplus-rust-parity
  title: 'Exp9885: Implement TAUTOLOGY-clean zero-unsafe pure-Rust GSM-Plus calibrated energy-head, KAN-TSL, 5-source transfer,
    Minimum-Support Pure-CAL150 OOF-Quantile FST-CP, e-Closure (2610.35821), SAFER, SCoRE, and SCRC scorer in crates/carnot-core/src/bin/contrastive_energy_9885.rs
    proving <=1e-12 float64 parity across all 900 items'
  phase: 4
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9885_v834_gsmplus_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9880-gsmplus-admission
    artifact_field: gsmplus_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9881-gsmplus-prospective-energy
    artifact_field: gsmplus_static_predictions_ready_score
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
  prompt: 'CONTEXT:

    V833 Exp9872 (results/experiment_9872_v833_prmbench_rust_parity.json, sha256:e5891ddb84477ecd809f29eef7c8d54be14bad795b2b1290f1a58a2fa6a5a4af)
    proved TAUTOLOGY-clean zero-unsafe pure-Rust PRMBench parity (max_abs_prob_diff_all_heads=8.88e-16, 100% decision agreement,
    12.37x descriptive batch speedup, 0 unsafe blocks, zero adversarial flags).

    This task extends Carnot''s dual-language Rust production path (FR-05/FR-08/NFR-01/NFR-02) to all 900 admitted GSM-Plus
    items (Exp9880) and all 14 sealed Exp9881 heads (including KAN-TSL, 5-source transfer, Minimum-Support Pure-CAL150 OOF-Quantile
    FST-CP, e-Closure 2610.35821, SAFER, SCoRE, and SCRC thresholds) in a fresh zero-unsafe binary crates/carnot-core/src/bin/contrastive_energy_9885.rs
    with <=1e-12 float64 parity and zero label access.


    EXISTING CODE TO READ FIRST:

    - crates/carnot-core/src/bin/contrastive_energy_9872.rs (READ-ONLY passed V833 TAUTOLOGY-clean Rust reference)

    - python/carnot/reporting/prmbench_rust_parity_9872.py (READ-ONLY passed V833 Python wrapper)

    - scripts/experiments/experiment_9872_v833_prmbench_rust_parity.py (READ-ONLY)


    TASK:

    Create ONLY new V834-owned Rust + Python parity files without modifying older Rust binaries or Python modules:

    - openspec/capabilities/gsmplus-rust-parity-9885/spec.md

    - crates/carnot-core/src/bin/contrastive_energy_9885.rs

    - python/carnot/reporting/gsmplus_rust_parity_9885.py

    - scripts/experiments/experiment_9885_v834_gsmplus_rust_parity.py

    - tests/python/test_gsmplus_rust_parity_9885.py

    1. Implement zero-unsafe pure-Rust float64 scoring for all 14 Exp9881 arms (linear, KAN-TSL, SVGP-KAN, 5-source transfer)
    and both Lane A (SAFER/SCoRE/SCRC) and Lane B (Minimum-Support Pure-CAL150 OOF-Quantile FST-CP + 2610.35821 e-Closure)
    decision rules across all 900 admitted GSM-Plus items (zero label access).

    2. Avoid V829 Exp9816''s TAUTOLOGY collision: emit a SINGLE top-level max_abs_prob_diff_all_heads float plus nested parity_breakdown
    per arm/split/rule (never duplicate subset-max top-level float64 ULP fields).

    3. Pass cargo fmt --check, cargo clippy -p carnot-core --bin contrastive_energy_9885 -- -D warnings, cargo test -p carnot-core
    --bin contrastive_energy_9885, and cargo build --release -p carnot-core --bin contrastive_energy_9885. Verify rust_unsafe_blocks_count
    == 0, max_abs_prob_diff_all_heads <= 1e-12, and decision_agreement_rate == 1.0. Record python_batch_ms, rust_batch_ms,
    and observed_speedup_ratio as reported measurements only (never a pass/fail gate).

    4. Explicitly assert milestone == "2026.12.834", task_id == "exp9885-gsmplus-rust-parity", and experiment_id == 9885 in
    owned tests.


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


    CONCRETE STEPS:

    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line before and after reading.

    2. Create openspec/capabilities/gsmplus-rust-parity-9885/spec.md and write crates/carnot-core/src/bin/contrastive_energy_9885.rs
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Run cargo fmt, clippy, test, and release build on contrastive_energy_9885, printing flushed progress lines before and
    after each cargo command.

    4. Write python/carnot/reporting/gsmplus_rust_parity_9885.py, scripts/experiments/experiment_9885_v834_gsmplus_rust_parity.py,
    and tests/python/test_gsmplus_rust_parity_9885.py in chunks of <=200 lines with flushed progress messages between tool
    calls.

    5. Run all 900-item Rust-vs-Python parity checks, owned gating checks (100.0 percent coverage, ruff, format, mypy --strict,
    spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint
    --strict), and bounded post-gate health_run (affects_gate=false), then publish results/experiment_9885_v834_gsmplus_rust_parity.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.834", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9885), task_id ("exp9885-gsmplus-rust-parity"), milestone ("2026.12.834"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("no_model_load_v834_gsmplus_rust_parity"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9885), reproducibility_checksum, methodology, runner_identity,
    phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_positive_v834_gsmplus_rust_parity or complete_disqualified_v834_gsmplus_rust_parity.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - gsmplus_rust_parity_ready_score: integer 0/1.

    - item_count (900), label_access_count (0), rust_unsafe_blocks_count (0), cargo_clippy_passed (true), cargo_test_passed
    (true), max_abs_prob_diff_all_heads (<=1e-12), decision_agreement_rate (1.0), parity_breakdown, python_batch_ms, rust_batch_ms,
    observed_speedup_ratio, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked, sample_size_budget,
    current_work_receipts.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9885_v834_gsmplus_rust_parity.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9886-capstone
  title: 'Exp9886: Unconditionally reconcile all 13 V834 outcomes (Exp9874-Exp9886), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V833 lineage read-only, explicitly assert milestone==2026.12.834 & task_id identity on every outcome
    row, profile phase spans, and freeze honest continuation boundaries for V835'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.834
  deliverable: results/experiment_9886_v834_capstone.json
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

    This is the unconditional capstone reconciliation for milestone 2026.12.834 (Exp9874-Exp9886). It runs regardless of upstream
    passes, nulls, or blocks, and MUST NEVER declare verdict_class="partial" for external upstream blocks or nulls (record
    the exact disposition of all 13 outcomes once and keep it).

    In V833, Exp9873 (results/experiment_9873_v833_capstone.json, sha256:6ce93e9098358f21fe319ba81903f128802ce8c923d8b86e2219d61735ca870b)
    passed cleanly (reconciliation_ready_score=1, milestone="2026.12.833", G1-G4 all true, unmet_gates=[], profiled phase_timings_s
    & cached_manifest_profile) and mechanically caught Exp9862''s stale milestone and Exp9865''s stale task_id.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/v833_capstone.py (READ-ONLY passed V833 reference)

    - scripts/experiments/experiment_9873_v833_capstone.py (READ-ONLY)

    - openspec/change-proposals/v833-capstone-inputs.json (READ-ONLY)

    - scripts/publication_gate.py (READ-ONLY stable G1-G4 gate calculator)

    - python/carnot/reporting/historical_contract_inputs.py (READ-ONLY; NEVER modify)


    TASK:

    Create ONLY new V834-owned capstone files without modifying older modules:

    - openspec/capabilities/v834-capstone-9886/spec.md

    - openspec/change-proposals/v834-capstone-inputs.json

    - python/carnot/reporting/v834_capstone.py

    - scripts/experiments/experiment_9886_v834_capstone.py

    - tests/python/test_v834_capstone_9886.py

    1. Unconditionally authenticate and reconcile all 13 V834 outcomes (Exp9874-Exp9886), checking exact milestone == "2026.12.834",
    exact task_id, and exact experiment_id on every outcome row (flagging any identity mismatch transparently as disposition="disqualified").

    2. Recompute stable G1-G4 via scripts/publication_gate.py --json (report unmet_gates and paper_ready; never use deprecated
    publication_blocker_count).

    3. Preserve V789-V833 lineage read-only with rollover-safe preserved-roadmap authentication (including V833 preserved
    design sha256:e939f4d070813b119ba006596ff70af41cf433b1c4f1e63f74809187c34b72a4 and queue sha256:46e8a04b67b5e67e32853d7549fd4299cc01ccb92fec1cb4a466efe441403ab8
    plus Exp9873 sha256:6ce93e9098358f21fe319ba81903f128802ce8c923d8b86e2219d61735ca870b).

    4. Profile disjoint monotonic phase_timings_s (launch, input_load, validation, compute, publication) and content-hash
    cached_manifest_profile, offload bulky tables to hashed sidecars so primary JSON stays strictly <10 MB, and freeze honest
    continuation_decisions for V835 (never retrying an honest null as a win).

    5. Explicitly assert milestone == "2026.12.834", task_id == "exp9886-capstone", and experiment_id == 9886 in owned tests.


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


    CONCRETE STEPS:

    1. Read the EXISTING CODE TO READ FIRST files and emit a flushed progress line before and after reading.

    2. Create openspec/capabilities/v834-capstone-9886/spec.md and openspec/change-proposals/v834-capstone-inputs.json isolating
    V789-V833 lineage; print a flushed progress line.

    3. Write python/carnot/reporting/v834_capstone.py, scripts/experiments/experiment_9886_v834_capstone.py, and tests/python/test_v834_capstone_9886.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run reconciliation across all 13 V834 outcomes plus scripts/publication_gate.py --json, printing flushed progress lines
    before and after each step.

    5. Run all owned gating checks (100.0 percent coverage, ruff, format, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict) and bounded post-gate health_run
    (affects_gate=false), then publish results/experiment_9886_v834_capstone.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.834", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9886), task_id ("exp9886-capstone"), milestone ("2026.12.834"), run_date, duration_s, gate_policy ("current_milestone_only_v1"),
    inference_substrate ("no_model_load_v834_capstone"), inference_substrate_class ("no_model_load"), MODEL_SPECS ([]), target_model
    ("not_applicable_no_model_load"), generated_tokens (0), verifier_is_oracle (false), random_seed (9886), reproducibility_checksum,
    methodology, runner_identity, phase_timings_s, phase_timing_basis, cached_manifest_profile, health_run.

    - honest_verdict: complete_positive_v834_reconciliation or complete_disqualified_v834_reconciliation.

    - verdict_class: positive | disqualified | blocked | null (NEVER partial for external upstream blocks/nulls).

    - reconciliation_ready_score: integer 0/1.

    - outcome_rows (all 13 Exp9874-Exp9886 rows), publication_gate_snapshot, unmet_gates, current_science_paper_ready, historical_lineage_count,
    preserved_v833_reference, preserved_v833_design_reference, preserved_v833_queue_reference, gsmplus_cohort_and_shards_summary,
    gsmplus_science_summary, shifted_learning_summary, gsmplus_cost_summary, gsmplus_rust_parity_summary, victris_summary,
    continuation_decisions, compact_table_references, rows, per_unit_rows, owned_statement_coverage, gate_check_summary, preconditions_checked,
    sample_size_budget, current_work_receipts.


    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9886_v834_capstone.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
```
