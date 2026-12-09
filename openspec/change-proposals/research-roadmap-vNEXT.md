# Carnot Research Roadmap v845: V844 Retained Dual Runtimes (Exp9774 L_pad=512 & Exp9981 L_pad=1024) & 13-Source Transfer Heads (Exp10012 Wikipedia through Exp9799 General), Unexposed Open-Domain Truthfulness Authority (TruthfulQA, 816 Balanced Unique-Question Items, 38 Categories, token_len_auroc=0.5142, Zero Overlap, Closing Open-Domain k=1 Singleton to k=2), Nested-shard_spec 3-Shard L_pad=512 Logits & 816-Item Admission, Sealed TEST300 Audit with Betting e-CRC (arXiv:2606.29054) + SLICE Conformal E-Values (arXiv:2610.13855) + Incremental Energy Fusion, Shifted Self-Learning (General vs Wikipedia -> TruthfulQA), Native Cost + First Causal Same-Cohort L_pad=512->1024 Configuration-Shift Audit (arXiv:2610.28937), Zero-Unsafe 24-Head Pure-Rust Parity, 14-Benchmark Regime & Energy-Fusion Synthesis (V828-V845, N=4,100), and Victris v46 (e-CRC / SLICE / Inference-Time Model Shift / Neuromorphic Constraint Compilation 2611.25352)

**Milestone:** 2026.12.845
**Created:** 2026-12-09 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.844, complete (`experiments_completed=13` in `results/operational_retro_2026_12_844.json`, `sha256:738392555f934c90493a273f0df56814a358107a3edf4b613e797b31cffe12b3`, `190.1 min` total). All thirteen tasks (`Exp10006`–`Exp10018`) passed cleanly under `gate_policy = current_milestone_only_v1` with zero adversarial flags and `identity_issues=[]`: `Exp10006` contract, `Exp10007` Victris `v45_exp10007` (`max_tick_ms=2.3276`, offline `null`), `Exp10008`–`Exp10011` nested-`shard_spec` TAUTOLOGY-clean `L_pad=1024` Wikipedia GPU1 shards and 900-item admission, `Exp10012` 23-head seal, `Exp10013` shifted self-learning, `Exp10014` sealed official Wikipedia `TEST300` audit (`combined_rich` `0.9758`/`0.0614` beat `probability_length_rich` `0.9536`/`0.0856` by `+2.23pp` AUROC `CI95 [+0.0082, +0.0382]` and `+0.0242` Brier `CI95 [+0.0093, +0.0394]` and certified `alpha=0.10` `FST-CP` at `120/300` & `2.50%` error; `cgm_semantic_energy` beat `cgm_prob_control` by `+14.15pp` AUROC `CI95 [+0.0702, +0.2121]`; `acl_localized_transfer` beat `fever_localized_transfer` by `+35.68pp` AUROC; primary `localized_contrastive_energy` tied `-2.12pp` honest null; discrete `CiteGuard` and Smoothed-CT both returned `0/1,947` discoveries under `CAL240` `n_null=120`), `Exp10015` first qualified native `L_pad=1024` complete-service cost (`0.0` drift, `100%` parity, `5.78x` frozen-LLM Amdahl ceiling, peak GPU1 VRAM `17,200 MB` / `6,946 MB` free), `Exp10016` zero-unsafe pure-Rust parity (`6.66e-16` item, `2.22e-16` token, `0` unsafe), `Exp10017` 13-benchmark synthesis (`N=3,800`), and `Exp10018` capstone (`G1–G4` all `true`, `unmet_gates=[]`, `historical_lineage_count=55`).
**Execution contract:** Exactly **14 tasks, Exp10019 through Exp10032**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V844 preserved queue](research-roadmap-v844-queue-preserved-20261209.yaml) (`sha256:28c33bb5d832bc4f8b772bfaab500005c0918865834b5951a5660331201e1762`) and [V844 preserved design](research-roadmap-v844-preserved-20261209.md) (`sha256:125c23b54edfc9bba923c110c7c904f836351112120e72a19b6566076e0cfc7d`) are saved byte for byte alongside `openspec/change-proposals/v844-contract-inputs.json` (`sha256:05871f887c46a8aa0c741b285281b69efd67c2ca54471d59bbc09ec8ccfeec18`), `openspec/change-proposals/v844-capstone-inputs.json` (`sha256:b881e1f68d53e7b9744e84afc5e4f91d0f82020fb1268aff7cfebdd4f2013ae0`), `results/operational_retro_2026_12_844.json` (`sha256:738392555f934c90493a273f0df56814a358107a3edf4b613e797b31cffe12b3`), and all V844 artifacts (`Exp10006`–`Exp10018`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V844 proved and why V845 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V844 Wikipedia Audit (`Exp10008`–`Exp10014`) | **13 OF 13 CLEAN; NESTED `shard_spec` TAUTOLOGY FIX PROVEN; ENERGY FUSION & `CGM` WINS:** `combined_rich` (`0.9758`/`0.0614`) beat `probability_length_rich` (`0.9536`/`0.0856`) by `+2.23pp` AUROC (`CI95 [+0.0082, +0.0382]`) and `+0.0242` Brier (`CI95 [+0.0093, +0.0394]`) and certified `alpha=0.10` `FST-CP` (`120/300` at `2.50%` error); `cgm_semantic_energy` beat `cgm_prob_control` by `+14.15pp` AUROC; `acl_localized_transfer` beat `fever_localized_transfer` by `+35.68pp` AUROC. | Primary standalone `localized_contrastive_energy` tied `-2.12pp` honest null; standalone energy heads abstained at `alpha=0.10` under `Pure-CAL240` `FST-CP`; discrete `CiteGuard` and tie-smoothed CT (`2611.27315`) both yielded `0/1,947` discoveries under `CAL240` `n_null=120`. |
| V844 Native `L_pad=1024` Cost & Rust Parity (`Exp10015`, `Exp10016`) | **FIRST QUALIFIED NATIVE `L_pad=1024` COST & 23-HEAD RUST PARITY:** `Exp10015` proved `0.0` drift, `100%` native parity, `5.78x` frozen-LLM Amdahl ceiling, and `17,200 MB` peak GPU1 VRAM (`6,946 MB` free). `Exp10016` proved `6.66e-16` item / `2.22e-16` token parity across 23 heads with `0` unsafe blocks. | No matched same-cohort `L_pad=512 -> L_pad=1024` experiment existed yet, so `Exp10017` reported `causal_padding_effect_identified=False`. V845 `Exp10029` closes that exact causal gap on `100` matched `TruthfulQA` items. |
| V844 13-Benchmark Synthesis (`Exp10017`, `N=3,800`) | **13 SEALED BENCHMARKS SYNTHESIZED (`N=3,800`):** Pooled standalone delta `-1.21pp` AUROC (`CI95 [-0.0275, +0.0033]`); `cgm_semantic_energy > cgm_prob_control` `+9.49pp` (`k=2`, `CI95 [+0.0130, +0.1769]`); `token_contrastive_energy` lost `-18.16pp` `span_auroc` (`k=3`, `I^2=0.0%`). | Left `open-domain ungrounded` as a singleton (`k=1`: `HaluEval/general`, imbalanced 44/300 errors) and never meta-analyzed `combined_rich` vs `probability_length_rich` across benchmarks. V845 closes both in `Exp10020`–`Exp10031` (`k=14`, `N=4,100`). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Open-Domain Truthfulness Singleton Closure `k=1 -> k=2`, Betting `e-CRC` Certification Phase Diagram `arXiv:2606.29054`, Causal Same-Cohort `L_pad=512 -> 1024` Configuration-Shift Audit `arXiv:2610.28937`, and 14-Benchmark Incremental Energy-Fusion Synthesis `N=4,100`):** `Exp10020` seals `816` completely unexposed unique-question balanced `TruthfulQA` items (`TRAIN300/CAL216/TEST300`, 38 misconception categories, `Adversarial` vs `Non-Adversarial`, deterministic closest-length incorrect pairing with `token_len_auroc=0.5142`, `max_tok=71 <= 512`, `0` overlap vs all V823–V844 rosters, `verifier_is_oracle=false`). `Exp10022`–`Exp10025` collect nested-`shard_spec` TAUTOLOGY-clean `L_pad=512` shards and admit all `816` items (`<=1e-12` cold recompute). `Exp10026` and `Exp10028` seal and audit 24 item heads (`10` in-domain + `14` zero-shot from all 13 retained authorities) testing Betting-Based `e-CRC` + Empirical Bernstein (`arXiv:2606.29054`) and `SLICE` conformal e-values (`arXiv:2610.13855`) alongside `Pure-CAL216` `FST-CP`, primary standalone energy, and secondary Incremental Energy Fusion (`combined_rich` vs `probability_length_rich`). `Exp10029` adds Carnot's first causal same-cohort `L_pad=512 -> L_pad=1024` audit on the exact same `100` `TruthfulQA` items (`arXiv:2610.28937` + `2608.01460`), and `Exp10031` synthesizes all 14 benchmarks (`N=4,100`), including the first 14-benchmark `combined_rich` incremental energy-fusion meta-analysis.
2. **FR-06 / FR-11 (Same-Regime `V828 General` vs Cross-Domain `V844 Wikipedia -> TruthfulQA STREAM300` Shifted Self-Learning + Victris `v46_exp10021`):** `Exp10021` advances Victris to `v46_exp10021` with Betting-Based `e-CRC` (`arXiv:2606.29054`), `SLICE` Conformal E-Value Test Martingale (`arXiv:2610.13855`), Inference-Time Model Shift Auditor (`arXiv:2610.28937`), Neuromorphic Constraint-Compilation Transition Guard (`arXiv:2611.25352`), and 46-generation Conformal Elo under the external 1000 ms reply budget only. `Exp10027` runs causal delayed-block FR-11 shifted self-learning (`V828 General` vs `V844 Wikipedia -> TruthfulQA STREAM300`) with `KAN-CL`, non-interfering `SLICE` martingale + `e-CRC` + `PACE` + `2608.01460` shadows, and real E2E-020 exit-73 recovery (`0.0` diff).
3. **FR-05 / FR-08 / NFR-01 / NFR-02 (Zero-Unsafe 24-Head + Betting `e-CRC` + `SLICE` Pure-Rust Parity + V844 Retro Telemetry & External Neuromorphic/Thermodynamic HW Map):** `Exp10030` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_10030.rs`, `<=1e-12` across `816` items, `24` item heads, Betting `e-CRC`, Empirical Bernstein, `SLICE` conformal e-values, and all `Pure-CAL216` lanes, `0` unsafe). Every task emits runner-entry monotonic `phase_timings_s`, `task_timestamps`, `task_clock_reference`, `runner_identity`, and task-linked `gpu_telemetry` per V844 retro; `Exp10029` updates the external hardware/Rust map including `arXiv:2611.25352` (zero local speedup claims).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V845. Generator weights stay frozen.

## Research recorded before experiment design

The V845 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-09 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *When Can Conformal Risk Control Certify LLM Outputs? Bounds, Impossibility, and Adaptation for Structured Generation* (Varun Kotte, [`arXiv:2606.29054`](https://arxiv.org/abs/2606.29054), Jun–Sep 2026) | Betting-Based `e-CRC` + Empirical Bernstein + Hoeffding feasibility-frontier phase diagram on `Pure-CAL216` (`Exp10026`, `Exp10028`, `Exp10030`, `Exp10031`), active controller in `Exp10021` (`v46_exp10021`), diagnostic shadow in `Exp10027` | Calibrated strictly on `CAL216`; never selects thresholds on `TEST300`; diagnostic shadow in `Exp10027` never alters confirmatory predictions |
| *Auditing Conformal Prediction for Language Models Under Inference-Time Model Shift* (Achref Doula et al., NeurIPS 2026, [`arXiv:2610.28937`](https://arxiv.org/abs/2610.28937), Oct 2026) | First causal same-cohort `L_pad=512 -> L_pad=1024` audit on the exact same `100` `TruthfulQA` items (`Exp10029`), integrated into `Exp10031` and active auditor in `Exp10021` | `label_access_count=0` inside `Exp10029`; frozen model weights and prompts (`generated_tokens=0`) |
| *SLICE: Sequential Likelihood-Free Inference via Conformal E-Values* (Cortinovis, Battaglia & Caron, [`arXiv:2610.13855`](https://arxiv.org/abs/2610.13855), Oct 2026) | Conformal e-value calibration (`Exp10026`, `Exp10028`, `Exp10030`), non-interfering sequential test-martingale shift shadow (`Exp10027`), active martingale controller in `Exp10021` | Predictable scores only; zero `TEST300` label leakage; `0.0` shadow non-interference diff in `Exp10027` |
| *Compiling Constraints into Neuromorphic Ising Machines* (Ahsan & Chakrabartty, [`arXiv:2611.25352`](https://arxiv.org/abs/2611.25352), Nov 2026), *CN101* (`2608.00754`), *Anechoic* (`2610.13368`), *FPGA-ASIC Ising Co-Design* (`2602.15985`), `Duchstf/KANELE`, `philtomson/KAN_LUT`, `srigas/jaxKAN`, Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph` | Active feasible-move constraint transition guard in `Exp10021`; external hardware/solver operation map in `Exp10029`; zero-unsafe pure-Rust parity in `Exp10030` | External leads only; zero local FPGA, ASIC, NPU, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 15 passed assets: Exp9774 L_pad=512 runtime + Exp9981 L_pad=1024 runtime + all 13 passed transfer head authorities (Exp10012 Wikipedia through Exp9799 General) + all 13 prior sealed audits & V844 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Betting e-CRC (2606.29054) + SLICE E-Values (2610.13855) + Causal Same-Cohort Pad Shift (2610.28937) + 14-Benchmark Incremental Energy-Fusion Synthesis"]
  C["Exp10019: V845 14-task contract, V780-V844 isolation, read-only historical_contract_inputs.py, retain 15 passed upstream assets + 13 sealed audits"]
  A["Exp10020: Seal 816 unexposed unique-question balanced TruthfulQA items (38 categories, token_len_auroc=0.5142, max_tok<=71, TRAIN300/CAL216/TEST300, 3x272 shards, vault unopened)"]
  V["Exp10021: Victris v46 Betting e-CRC (2606.29054), SLICE Martingale (2610.13855), Model-Shift Audit (2610.28937), Neuromorphic Guard (2611.25352), 46-Gen Conformal Elo"]
  SA["Exp10022: TruthfulQA Shard A (nested shard_spec 0:272, 546 GPU1 L_pad=512 fwds, 28 .npy pairs, sidecar resume, zero TAUTOLOGY)"]
  SB["Exp10023: TruthfulQA Shard B (nested shard_spec 272:544, 546 GPU1 L_pad=512 fwds, 28 .npy pairs, sidecar resume, zero TAUTOLOGY)"]
  SC["Exp10024: TruthfulQA Shard C (nested shard_spec 544:816, 546 GPU1 L_pad=512 fwds, 28 .npy pairs, sidecar resume, zero TAUTOLOGY)"]
  M["Exp10025: Admit all 816 TruthfulQA items + 84-pair float64 recompute (<=1e-12) + CGM/Semantic/Spilled/CORTEX/GURI/SHARS/PACE features (label_access_count=0)"]
  S["Exp10026: 24 prospective TruthfulQA item heads (10 in-domain + 14 zero-shot from 13 authorities) + Betting e-CRC (2606.29054) + SLICE (2610.13855) + Pure-CAL216 FST-CP/HG-CRC/DS-CP/CSA/CLIFT/e-Closure"]
  L["Exp10027: TAUTOLOGY-clean FR-11 shifted self-learning (General vs Wikipedia -> TruthfulQA STREAM300, KAN-CL, SLICE/e-CRC/PACE shadows, E2E-020 exit-73 recovery)"]
  E["Exp10028: One-shot sealed TruthfulQA TEST300 audit (N=300, 10k bootstrap, seed=10020) + Incremental Energy Fusion + e-CRC phase diagram + SLICE + Adversarial/TRACT tertiles"]
  K["Exp10029: Native L_pad=512 complete-service cost (3 GPU1 procs, 600 fwds) + FIRST Causal Same-Cohort L_pad=512->1024 Pad-Shift Audit (200 fwds, 2610.28937) + 2026 HW/Rust map"]
  R["Exp10030: TAUTOLOGY-clean zero-unsafe pure-Rust 24-head + Betting e-CRC + SLICE parity (<=1e-12 on 816 items, 0 unsafe)"]
  X["Exp10031: Dedicated 14-Benchmark Cross-Domain, Cross-Length & Incremental Energy-Fusion Synthesis (V828-V845, N=4,100, open-domain k=2, combined_rich meta, causal pad shift, 14x14 transfer)"]
  Z["Exp10032: Unconditional 14-outcome V845 capstone reconciliation (milestone==2026.12.845, G1-G4, V789-V844 lineage count 56, V846 boundaries)"]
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
  C -. "static & 13-source transfer authorities" .-> S
  C -. "online & General/Wikipedia authorities" .-> L
  C -. "retained Exp9774 L_pad=512 + Exp9981 L_pad=1024 runtimes" .-> K
  S --> K
  L --> K
  M --> R
  S --> R
  C --> X
  E --> X
  K --> X
  E --> Z
  K --> Z
  R --> Z
  X --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. `Exp10020` seals `TruthfulQA` `TRAIN300/CAL216/TEST300` roles before evaluator vault materialization; `Exp10022`–`Exp10027`, `Exp10029`, and `Exp10030` keep `TEST300` labels strictly unopened; `Exp10028` opens `TEST300` labels once after authenticating `Exp10026` and `Exp10027` seals; and `Exp10031` reads only published sealed audit JSONs plus `Exp10029` with `label_access_count=0`. All four GPU tasks (`Exp10022`–`Exp10024`, `Exp10029`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V845 Contract (Retaining 15 Passed Upstream Assets), Unexposed `TruthfulQA` Cohort Authority, and Victris v46 (`Exp10019`–`Exp10021`)

`Exp10019` qualifies the 14-task V845 (`2026.12.845`) contract, isolates V780–V844 data-driven in `v845-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all 15 passed upstream scientific assets (`Exp9774` `L_pad=512` runtime, `Exp9981` `L_pad=1024` runtime, plus all 13 passed transfer head authorities `Exp10012` Wikipedia through `Exp9799` General) plus all 13 prior sealed audits and `Exp10017`/`Exp10018` V844 lineage.

`Exp10020` seals `816` completely unexposed unique-question balanced `TruthfulQA` items (`<=512` `Qwen3.8-27B` tokens, 38 misconception categories, `Adversarial` vs `Non-Adversarial`, deterministic closest-length incorrect pairing with `token_len_auroc=0.5142`, `max_tok=71`, `0` overlap vs all V823–V844 rosters, `TRAIN300/CAL216/TEST300`, 3 equal `272`-item shards, sealed `TEST300` vault), closing the open-domain `k=1` singleton gap.

`Exp10021` advances FR-11 continuous self-learning in Victris from `v45_exp10007` to `v46_exp10021` with Betting-Based `e-CRC` (`arXiv:2606.29054`), `SLICE` Conformal E-Value Test Martingale (`arXiv:2610.13855`), Inference-Time Model Shift Auditor (`arXiv:2610.28937`), Neuromorphic Constraint-Compilation Transition Guard (`arXiv:2611.25352`), and 46-generation Conformal Elo under the external 1000 ms reply budget only.

## Phase 2 — TAUTOLOGY-Clean Nested-`shard_spec` 3-Shard `L_pad=512` `TruthfulQA` GPU1 Logits and 816-Item Admission (`Exp10022`–`Exp10025`)

`Exp10022`, `Exp10023`, and `Exp10024` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three `Exp10020` `TruthfulQA` shards (`0:272`, `272:544`, `544:816`; `544` collection forwards + `2` spot-check forwards = `546` live forwards and `28` raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, compact sidecar atomic resume `0.0` diff, task-linked `gpu_telemetry`, structured dict `phase_timings_s`), nesting slice bounds strictly inside `shard_spec` with a 3-range `adversarial_verify.py` unit test.

`Exp10025` admits all `816` `TruthfulQA` items across `Exp10022`–`Exp10024`, cold-recomputes all `84` raw `.npy` pairs in float64 (`diff <= 1e-12`), derives symmetric `CGM` + Semantic/Spilled/CORTEX/`GURI`/`SHARS`/`PACE`/Configuration-Shift features with `label_access_count=0`, and publishes hashed `TRAIN300/CAL216/TEST300` and `STREAM300` views.

## Phase 3 — `TruthfulQA` 24-Head Prospective Static & 13-Source Transfer + Betting `e-CRC` & `SLICE`, Shifted Self-Learning, and Sealed `TEST300` Audit (`Exp10026`–`Exp10028`)

`Exp10026` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `TRAIN300/CAL216`, sealing 24 prospective item arms (10 in-domain + 14 unchanged zero-shot heads from all 13 retained authorities) plus Betting-Based `e-CRC` & Empirical Bernstein (`arXiv:2606.29054`), `SLICE` Conformal E-Values (`arXiv:2610.13855`), and `Pure-CAL216` `FST-CP`/`HG-CRC`/`DS-CP`/`CSA`/`CLIFT`/`e-Closure` strictly before `TEST300` access.

`Exp10027` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted self-learning (`V828 General` open-domain prior vs `V844 Wikipedia` grounded-factual prior -> `TruthfulQA STREAM300`, 10 blocks of 30) with `KAN-CL`, non-interfering `SLICE` martingale + `e-CRC` + `PACE` + `2608.01460` + `UP-OCP`/`OLCP`/IPW-OCP shadows, and real E2E-020 exit-73 crash recovery (`0.0` diff).

`Exp10028` authenticates `Exp10026` and `Exp10027` seals before opening `Exp10020`'s `TEST300` labels once (`N=300`, 10,000 draws, `seed=10020`), auditing Open-Domain `GAP-ORACLE-DISTINCT`, Incremental Energy Fusion (`combined_rich` vs `probability_length_rich`), Betting `e-CRC` vs Empirical Bernstein vs `Pure-CAL216` `FST-CP` (`2606.29054`), `SLICE` conformal e-values (`2610.13855`), symmetric `CGM`, `TOUCKAN`, `Adversarial` vs `Non-Adversarial` + `TRACT` length tertiles, 13-source transfer, and shifted self-learning.

## Phase 4 — Native Cost + First Causal Same-Cohort `L_pad=512 -> 1024` Configuration-Shift Audit, Zero-Unsafe 24-Head Pure-Rust Parity, Dedicated 14-Benchmark Regime & Energy-Fusion Synthesis (`N=4,100`), and Unconditional V845 Capstone (`Exp10029`–`Exp10032`)

`Exp10029` benchmarks native `L_pad=512` complete-service cost across 3 fresh GPU1 processes on the first 100 `TruthfulQA` `TEST300` items (`600` live forwards, `0.0` drift, `100%` parity, shared-prep A/B `0.0` diff) AND executes Carnot's **first causal same-cohort Inference-Time Configuration-Shift audit (`arXiv:2610.28937` + `2608.01460`)** by running the exact same 100 items under retained `Exp9981` `L_pad=1024` (`200` live forwards, `label_access_count=0`, `generated_tokens=0`), isolating pure padding shift on logits, energies, probabilities, and `FST-CP`/`e-CRC` decision flips with zero domain/cohort/CAL confounding, plus updates the 2026 external hardware/Rust map (incl. `arXiv:2611.25352`, zero local speedup claims).

`Exp10030` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_10030.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all `816` admitted `TruthfulQA` items across all 24 item heads plus Betting `e-CRC` (`2606.29054`), Empirical Bernstein, `SLICE` conformal e-values (`2610.13855`), and all `Pure-CAL216` lanes (`<=1e-12` float64 parity, `100%` decision agreement, `0` unsafe).

`Exp10031` executes a dedicated, pure-CPU, read-only, SHA256-authenticated **14-benchmark cross-domain, cross-length & incremental energy-fusion regime synthesis (`V828`–`V845`, `N=4,100` sealed `TEST` items)** upgrading `Exp10017` (`k=13`, `N=3,800`): moves `open-domain ungrounded` from singleton `k=1` to `k=2`, adds the first 14-benchmark DerSimonian-Laird meta-analysis of **`combined_rich` vs `probability_length_rich`**, integrates `Exp10029`'s causal same-cohort `L_pad=512 -> 1024` padding shift, synthesizes `CGM` (`k=3`) and Betting `e-CRC` vs `FST-CP`, and produces leave-one-out sensitivity and the 14x14 transfer matrix with `label_access_count=0`.

`Exp10032` unconditionally reconciles all 14 V845 outcomes (`Exp10019`–`Exp10032`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V844 lineage read-only (`historical_lineage_count=56`), integrates `Exp10028` `TruthfulQA` audit, `Exp10029` cost & causal pad-shift audit, `Exp10030` 24-head Rust parity, `Exp10031` 14-benchmark synthesis (`N=4,100`), and `Exp10021` Victris v46, asserts `milestone == "2026.12.845"`, exact `task_id`, and integer `random_seed` on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V846.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, and AST import inspection, then bounded non-blocking `health_run`; 84-pair float64 recompute, 24-arm + Betting `e-CRC`/`SLICE` fitting, 10,000-draw paired bootstrap, 14-benchmark DerSimonian-Laird meta-synthesis, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 15 GiB free for 84 fresh `L_pad=512` `TruthfulQA` raw dual-pass `.npy` logit pairs, compact checkpoint sidecars, causal pad-shift comparison sidecars, hashed artifacts, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp10022`–`Exp10024` Shards A/B/C at retained `Exp9774` `L_pad=512` and `Exp10029` native `L_pad=512` cost + retained `Exp9981` `L_pad=1024` causal pad-shift audit) use GPU1 (`CUDA_VISIBLE_DEVICES=1`, `generated_tokens=0`), logging explicit task-linked `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and structured dict `phase_timings_s`. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp10022`–`Exp10024`, `Exp10029`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp10021` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. Neuromorphic Constraint Compilation (`2611.25352`), `CN101` (`2608.00754`), `Anechoic` (`2610.13368`), `2602.15985`, `Duchstf/KANELE`, `philtomson/KAN_LUT`, `srigas/jaxKAN`, Extropic `Z1`/`Z1T`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.845"`, exact `task_id`, exact `experiment_id`, integer `random_seed`, `sha256` `reproducibility_checksum`, and all four severity branches of unified `verifier_check` in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, structured dict `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`.

`Exp10019` (contract) uses Claude Opus (`max_turns=100`). Formulaic `TruthfulQA` Shards A/B/C, 816-item admission, and zero-unsafe 24-head + Betting `e-CRC`/`SLICE` pure-Rust parity (`Exp10022`, `Exp10023`, `Exp10024`, `Exp10025`, `Exp10030`) use Codex `gpt-6.1-sol`. `TruthfulQA` cohort authority, Victris v46, prospective static/13-source transfer + Betting `e-CRC`/`SLICE`, shifted self-learning, sealed `TEST300` audit, native cost + causal same-cohort pad-shift audit, dedicated 14-benchmark regime & energy-fusion synthesis, and capstone reconciliation (`Exp10020`, `Exp10021`, `Exp10026`, `Exp10027`, `Exp10028`, `Exp10029`, `Exp10031`, `Exp10032`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all ten CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp10019`, `Exp10021`, and `Exp10032` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp10019-contract | None; authenticate own inputs |
| exp10020-truthfulqa-cohort-authority | exp10019-contract.contract_ready_score |
| exp10021-victris-ecrc-slice-model-shift | None; authenticate own inputs |
| exp10022-truthfulqa-logits-a | exp10019-contract.v826_runtime_retained_score; exp10020-truthfulqa-cohort-authority.truthfulqa_cohort_authority_ready_score |
| exp10023-truthfulqa-logits-b | exp10019-contract.v826_runtime_retained_score; exp10020-truthfulqa-cohort-authority.truthfulqa_cohort_authority_ready_score |
| exp10024-truthfulqa-logits-c | exp10019-contract.v826_runtime_retained_score; exp10020-truthfulqa-cohort-authority.truthfulqa_cohort_authority_ready_score |
| exp10025-truthfulqa-admission | exp10020-truthfulqa-cohort-authority.truthfulqa_cohort_authority_ready_score; exp10022-truthfulqa-logits-a.truthfulqa_logits_a_ready_score; exp10023-truthfulqa-logits-b.truthfulqa_logits_b_ready_score; exp10024-truthfulqa-logits-c.truthfulqa_logits_c_ready_score |
| exp10026-truthfulqa-prospective-energy | exp10025-truthfulqa-admission.truthfulqa_admission_ready_score; exp10019-contract.static_methods_ready_score; exp10019-contract.v844_wiki_heads_retained_score; exp10019-contract.v842_acl_heads_retained_score; exp10019-contract.v840_mmlupro_heads_retained_score; exp10019-contract.v838_nlifever_heads_retained_score; exp10019-contract.v837_tool_heads_retained_score; exp10019-contract.v836_readme_heads_retained_score; exp10019-contract.v835_summ_heads_retained_score; exp10019-contract.v834_gsmplus_heads_retained_score; exp10019-contract.v833_prmbench_heads_retained_score; exp10019-contract.v831_fever_heads_retained_score; exp10019-contract.v830_qa_heads_retained_score; exp10019-contract.v829_dialogue_heads_retained_score; exp10019-contract.v828_general_heads_retained_score |
| exp10027-truthfulqa-shifted-self-learning | exp10025-truthfulqa-admission.truthfulqa_admission_ready_score; exp10019-contract.online_methods_ready_score; exp10019-contract.v828_general_heads_retained_score; exp10019-contract.v844_wiki_heads_retained_score |
| exp10028-truthfulqa-decision-audit | exp10025-truthfulqa-admission.truthfulqa_admission_ready_score; exp10026-truthfulqa-prospective-energy.truthfulqa_static_predictions_ready_score; exp10027-truthfulqa-shifted-self-learning.truthfulqa_online_predictions_ready_score |
| exp10029-truthfulqa-complete-cost-and-pad-shift | exp10019-contract.v826_runtime_retained_score; exp10019-contract.v842_pad1024_runtime_retained_score; exp10026-truthfulqa-prospective-energy.truthfulqa_static_predictions_ready_score; exp10027-truthfulqa-shifted-self-learning.truthfulqa_online_predictions_ready_score |
| exp10030-truthfulqa-rust-parity | exp10025-truthfulqa-admission.truthfulqa_admission_ready_score; exp10026-truthfulqa-prospective-energy.truthfulqa_static_predictions_ready_score |
| exp10031-fourteen-benchmark-regime-synthesis | exp10019-contract.contract_ready_score; exp10028-truthfulqa-decision-audit.truthfulqa_audit_complete_score; exp10029-truthfulqa-complete-cost-and-pad-shift.causal_pad_shift_ready_score |
| exp10032-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp10019 through Exp10032, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp10019-contract | results/experiment_10019_v845_contract.json |
| 2 | 1 | exp10020-truthfulqa-cohort-authority | results/experiment_10020_v845_truthfulqa_cohort_authority.json |
| 3 | 1 | exp10021-victris-ecrc-slice-model-shift | results/experiment_10021_v845_victris_ecrc_slice_model_shift.json |
| 4 | 2 | exp10022-truthfulqa-logits-a | results/experiment_10022_v845_truthfulqa_logits_a.json |
| 5 | 2 | exp10023-truthfulqa-logits-b | results/experiment_10023_v845_truthfulqa_logits_b.json |
| 6 | 2 | exp10024-truthfulqa-logits-c | results/experiment_10024_v845_truthfulqa_logits_c.json |
| 7 | 2 | exp10025-truthfulqa-admission | results/experiment_10025_v845_truthfulqa_admission.json |
| 8 | 3 | exp10026-truthfulqa-prospective-energy | results/experiment_10026_v845_truthfulqa_prospective_energy.json |
| 9 | 3 | exp10027-truthfulqa-shifted-self-learning | results/experiment_10027_v845_truthfulqa_shifted_self_learning.json |
| 10 | 3 | exp10028-truthfulqa-decision-audit | results/experiment_10028_v845_truthfulqa_decision_audit.json |
| 11 | 4 | exp10029-truthfulqa-complete-cost-and-pad-shift | results/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json |
| 12 | 4 | exp10030-truthfulqa-rust-parity | results/experiment_10030_v845_truthfulqa_rust_parity.json |
| 13 | 4 | exp10031-fourteen-benchmark-regime-synthesis | results/experiment_10031_v845_fourteen_benchmark_regime_synthesis.json |
| 14 | 4 | exp10032-capstone | results/experiment_10032_v845_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.845
milestone_title: V844 Retained Dual Runtimes (Exp9774 L_pad=512 & Exp9981 L_pad=1024) & 13-Source Transfer Heads (Exp10012
  Wikipedia through Exp9799 General), Unexposed Open-Domain Truthfulness Authority (TruthfulQA, 816 Balanced Unique-Question
  Items, 38 Categories, token_len_auroc=0.5142, Zero Overlap, Closing Open-Domain k=1 Singleton to k=2), Nested-shard_spec
  3-Shard L_pad=512 Logits & 816-Item Admission, Sealed TEST300 Audit with Betting e-CRC (arXiv:2606.29054) + SLICE Conformal
  E-Values (arXiv:2610.13855) + Incremental Energy Fusion, Shifted Self-Learning (General vs Wikipedia -> TruthfulQA), Native
  Cost + First Causal Same-Cohort L_pad=512->1024 Configuration-Shift Audit (arXiv:2610.28937), Zero-Unsafe 24-Head Pure-Rust
  Parity, 14-Benchmark Regime & Energy-Fusion Synthesis (V828-V845, N=4,100), and Victris v46 (e-CRC / SLICE / Inference-Time
  Model Shift / Neuromorphic Constraint Compilation 2611.25352)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp10019-contract
  title: 'Exp10019: Qualify 14-task V845 contract with read-only historical_contract_inputs.py (V780-V844 isolation), nested-shard_spec
    TAUTOLOGY prevention, runner-entry dict phase_timings_s, unified verifier_check, explicit random_seed/reproducibility_checksum,
    and retain 15 passed upstream assets (Exp9774 L_pad=512 runtime + Exp9981 L_pad=1024 runtime + all 13 passed transfer
    head authorities Exp10012 Wikipedia through Exp9799 General) plus all 13 prior sealed audits and V844 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10019_v845_contract.json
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
  prompt: "CONTEXT:\nV844 (2026.12.844) completed all 13 tasks cleanly in 190.1 min with zero adversarial flags and zero identity\
    \ issues (results/operational_retro_2026_12_844.json, sha256:738392555f934c90493a273f0df56814a358107a3edf4b613e797b31cffe12b3).\
    \ Exp10006 contract (sha256:380c2b8955742f12aaad77f3cd1d5c3ff24838b941aeb7bfb8320d4ea1b45076), Exp10007 Victris v45 (sha256:0015593e50674c5810be6131fef91a8fe34b9464d11d40d15d02284098ad7f0c,\
    \ max_tick_ms=2.3276, offline null), Exp10008-Exp10010 nested-shard_spec L_pad=1024 Wikipedia GPU1 shards (sha256:e748b32c50ad4bdd62c492f6550a2107514940f515b1d9aa93ac1035442f3203,\
    \ sha256:5579c00765eac961215c4fa41d33abda6044e5a2a6dd004933550465ec2e4dd2, sha256:c05dc805cbea2c131faff26eea1f037f69a242a68bda2cfa40e8ddfebafc8a9a),\
    \ Exp10011 900-item admission (sha256:5cd7f2293a4c50af80dde3e3a426fbbac9da1fbe1b6809a67fab9e4eb31178b1), Exp10012 23-head\
    \ seal (sha256:95c724e0154111fb98469d5b8e50a9529feb3ccc1a2d8e498dbb9aa4ebd93695), Exp10013 shifted self-learning (sha256:a827cc9be8d341c4fed90c1aa4c0cc202154c38a2ff7310853d42ac0ae8f12b5),\
    \ Exp10014 sealed official Wikipedia TEST300 audit (sha256:a092f64152ac30ea0855d27ccc246912f5b8a3e7e7de6d175e10d160f98509f4:\
    \ combined_rich 0.9758/0.0614 beat probability_length_rich 0.9536/0.0856 by +2.23pp AUROC CI95 [+0.0082, +0.0382] and\
    \ +0.0242 Brier CI95 [+0.0093, +0.0394] and certified alpha=0.10 FST-CP at 120/300 & 2.50% error; cgm_semantic_energy\
    \ beat cgm_prob_control by +14.15pp AUROC CI95 [+0.0702, +0.2121]; acl_localized_transfer beat fever_localized_transfer\
    \ by +35.68pp AUROC; primary localized_contrastive_energy tied -2.12pp honest null; discrete CiteGuard & Smoothed-CT both\
    \ hit 0/1,947 discoveries under CAL240 n_null=120), Exp10015 first qualified native L_pad=1024 complete-service cost (sha256:5ac20c17debb0e192ef72dbcaa1aa272ba1f4948adfeb9dccca8712107fa7194:\
    \ 0.0 drift, 100% parity, 5.78x Amdahl ceiling, peak GPU1 VRAM 17,200 MB / 6,946 MB free), Exp10016 zero-unsafe pure-Rust\
    \ parity (sha256:858f5f4e599bdacba11f77db9b7e9e83dc4646b045e04e130aba4dae6efe3b07: 6.66e-16 item, 2.22e-16 token, 0 unsafe),\
    \ Exp10017 13-benchmark synthesis N=3,800 (sha256:bf829ede06379c3f89384aa937ef7ef0251904bfbdb53c38b0ce4d8f84a067ea), and\
    \ Exp10018 capstone (sha256:f9a658039d446c37ae4af5b31fb248838bf4930aaedf6c6ca2933422a80d2b9f, G1-G4 all true, identity_issues=[],\
    \ historical_lineage_count=55) all passed under gate_policy = current_milestone_only_v1.\nPreserved V844 assets on disk:\n\
    - Preserved V844 design: openspec/change-proposals/research-roadmap-v844-preserved-20261209.md (sha256:125c23b54edfc9bba923c110c7c904f836351112120e72a19b6566076e0cfc7d)\n\
    - Preserved V844 queue: openspec/change-proposals/research-roadmap-v844-queue-preserved-20261209.yaml (sha256:28c33bb5d832bc4f8b772bfaab500005c0918865834b5951a5660331201e1762)\n\
    - V844 contract inputs: openspec/change-proposals/v844-contract-inputs.json (sha256:05871f887c46a8aa0c741b285281b69efd67c2ca54471d59bbc09ec8ccfeec18)\n\
    - V844 capstone inputs: openspec/change-proposals/v844-capstone-inputs.json (sha256:b881e1f68d53e7b9744e84afc5e4f91d0f82020fb1268aff7cfebdd4f2013ae0)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v844_contract.py (READ-ONLY passed V844 reference)\n- python/carnot/reporting/v844_contract_evidence.py\
    \ (READ-ONLY passed V844 reference)\n- scripts/experiments/experiment_10006_v844_contract.py (READ-ONLY)\n- tests/python/test_v844_contract_10006.py\
    \ (READ-ONLY)\n- openspec/change-proposals/v844-contract-inputs.json (READ-ONLY)\n\nTASK:\nQualify the 14-task V845 (2026.12.845,\
    \ Exp10019-Exp10032) contract, isolate V780-V844 data-driven inside openspec/change-proposals/v845-contract-inputs.json\
    \ without modifying python/carnot/reporting/historical_contract_inputs.py, and directly retain all 15 passed upstream\
    \ scientific assets plus all 13 prior sealed audit references (Exp9801 through Exp10014) and Exp10017/Exp10018 V844 lineage.\n\
    1. Create ONLY new V845-owned files:\n   - openspec/capabilities/v845-contract-10019/spec.md\n   - openspec/change-proposals/v845-contract-inputs.json\n\
    \   - python/carnot/reporting/v845_contract_evidence.py\n   - python/carnot/reporting/v845_contract.py\n   - scripts/experiments/experiment_10019_v845_contract.py\n\
    \   - tests/python/test_v845_contract_10019.py\n2. Verify byte-for-byte parity between research-roadmap-next.yaml (or\
    \ activated research-roadmap.yaml when active milestone == 2026.12.845) and the embedded YAML block inside openspec/change-proposals/research-roadmap-vNEXT.md\
    \ across all 14 tasks (Exp10019-Exp10032), exact task order, structured gated_on contracts, and prior_failures fields.\n\
    3. Authenticate and directly retain all 15 passed upstream scientific assets by SHA256:\n   - Exp9774 L_pad=512 runtime\
    \ (v826_runtime_retained_score)\n   - Exp9981 L_pad=1024 runtime (v842_pad1024_runtime_retained_score)\n   - All 13 passed\
    \ transfer head authorities: Exp10012 Wikipedia (v844_wiki_heads_retained_score), Exp9987 ACL (v842_acl_heads_retained_score),\
    \ Exp9958 MMLU-Pro (v840_mmlupro_heads_retained_score), Exp9933 NLI-FEVER (v838_nlifever_heads_retained_score), Exp9920\
    \ Tool-Output (v837_tool_heads_retained_score), Exp9907 README (v836_readme_heads_retained_score), Exp9894 Summ (v835_summ_heads_retained_score),\
    \ Exp9881 GSM-Plus (v834_gsmplus_heads_retained_score), Exp9868 PRMBench (v833_prmbench_heads_retained_score), Exp9838\
    \ FEVER (v831_fever_heads_retained_score), Exp9825 QA (v830_qa_heads_retained_score), Exp9812 Dialogue (v829_dialogue_heads_retained_score),\
    \ Exp9799 General (v828_general_heads_retained_score).\n   - Also authenticate all 13 prior sealed audit JSONs (Exp9801,\
    \ Exp9814, Exp9827, Exp9840, Exp9870, Exp9883, Exp9896, Exp9909, Exp9922, Exp9935, Exp9960, Exp9989, Exp10014) plus Exp10017\
    \ (13-benchmark synthesis) and Exp10018 (V844 capstone) in sealed_thirteen_audit_references.\n4. Keep python/carnot/reporting/historical_contract_inputs.py\
    \ strictly unmodified (verify via git diff / SHA256).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any\nconflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score,\n   depend only on checks of the code that this milestone\
    \ creates or changes. Those checks\n   include every existing test that imports a changed module. If there is nothing\
    \ to\n   check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical\
    \ shards, repository-wide\n   suites) are a repository health run. Run it after the gating checks, with a time\n   limit.\
    \ The artifact field health_run is required: record what ran, and every failure\n   and timeout. A health run result never\
    \ changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n\
    \   measurement. It is never part of pass or fail, and new tests do not assert it.\n   Exception: the external Victris\
    \ 1000 ms reply budget remains a gate. Process\n   safety timeouts and artifact fabrication checks (such as minimum duration)\
    \ remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE\
    \ STEPS:\n1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating\
    \ V844 preserved files and all 15 retained upstream assets.\n2. Add REQ-REPORT-10019-* / SCENARIO-REPORT-10019-* specs,\
    \ then write v845-contract-inputs.json, v845_contract_evidence.py, v845_contract.py, experiment_10019_v845_contract.py,\
    \ and test_v845_contract_10019.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print flushed progress\
    \ lines before and after each qualification phase (roadmap parity, retained asset authentication, owned tests & coverage,\
    \ AST importer check, ruff/mypy/spec/cold replay/adversarial_verify/row lint, and post-gate health_run).\n4. Publish results/experiment_10019_v845_contract.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10019), task_id\
    \ ('exp10019-contract'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed (10019), reproducibility_checksum,\
    \ verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'),\
    \ verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ contract_ready_score, source_ready_score, static_methods_ready_score, online_methods_ready_score, replay_authority_ready_score,\
    \ v826_runtime_retained_score, v842_pad1024_runtime_retained_score, v844_wiki_heads_retained_score, v842_acl_heads_retained_score,\
    \ v840_mmlupro_heads_retained_score, v838_nlifever_heads_retained_score, v837_tool_heads_retained_score, v836_readme_heads_retained_score,\
    \ v835_summ_heads_retained_score, v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score, v831_fever_heads_retained_score,\
    \ v830_qa_heads_retained_score, v829_dialogue_heads_retained_score, v828_general_heads_retained_score, sealed_thirteen_audit_references,\
    \ full_task_objects, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_10019_v845_contract.py --date {date}. Do NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp10020-truthfulqa-cohort-authority
  title: 'Exp10020: Seal 816 completely unexposed unique-question balanced TruthfulQA items (<=512 Qwen3.8-27B tokens, 38
    misconception categories, Adversarial vs Non-Adversarial, deterministic closest-length incorrect pairing with token_len_auroc=0.5142,
    0 shingle overlap vs V823-V844, TRAIN300/CAL216/TEST300, 3 equal 272-item shards, sealed TEST300 evaluator vault) closing
    the open-domain k=1 singleton gap'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10020_v845_truthfulqa_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10019-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9966-acl-cohort-authority
    verdict: blocked_v841_acl_source_eligibility_mismatch
    addressed_by: In V841, Exp9966 (results/experiment_9966_v841_acl_cohort_authority.json, sha256:cfa800620672298f4abae8b258a10d004c9e3d9804d6add84412784f9b6485e8)
      passed ALL 10 technical gates (owned_tests, ast_importer_check, ruff, format, strict mypy, spec_coverage, 100.0 percent
      owned coverage across 376/376 statements, outside_checkout_cold_replay exit 0, adversarial_verify, strict_rows) and
      materialized zero public roster or vault (zero exposure). It blocked solely because acl_cohort_authority_9966.py:295
      enforced brittle exact equality len(official) != 78 (from a quick planning pre-estimate) when the exact frozen Qwen3.8-27B
      tokenizer + corpus-bounded 12-word shingle filter measured 79 eligible official test-00000 rows (1 MORE clean row) and
      903 total eligible unique-context rows (448 faith, 455 hallu, excluded_shingle_overlap_count=1). Exp9980 keeps the exact
      same eligibility filter (zero label-driven reselection), replaces exact equality ==78 with the Range-Checked All-Eligible-Official-Holdout
      Rule (75 <= len(official) <= 150 plus algebraic class-pool feasibility for 840 balanced TRAIN300/CAL240/TEST300 items,
      admitting all 79 measured eligible official test rows + 221 disjoint train rows into balanced TEST300 with fresh seed=9980),
      and adds owned unit tests covering boundary official counts (78, 79, 80 pass; <75 or infeasible class balance fail closed).
    retire_if_same_verdict: true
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
  - experiment_id: exp2823
    verdict: flagged_adversarial_fabricated_95us
    addressed_by: In 2026.05.267, exp2823 was fabricated under gemini-cli in 95 microseconds with no real model or dataset
      run; ops/exclusion_manifest.yaml explicitly marked it 'Honest re-run under codex/claude pending'. Exp10020 runs deterministically
      under Claude/Python on authenticated cached truthful_qa/generation/validation-00000-of-00001.parquet (sha256:dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5)
      with frozen Qwen3.8-27B vocab_only tokenization, outside-checkout cold replay, 100.0 percent owned statement coverage,
      and unified adversarial_verify.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\nV844 (2026.12.844) completed all 13 tasks cleanly in 190.1 min with zero adversarial flags and zero identity\
    \ issues (results/operational_retro_2026_12_844.json, sha256:738392555f934c90493a273f0df56814a358107a3edf4b613e797b31cffe12b3).\
    \ Exp10006 contract (sha256:380c2b8955742f12aaad77f3cd1d5c3ff24838b941aeb7bfb8320d4ea1b45076), Exp10007 Victris v45 (sha256:0015593e50674c5810be6131fef91a8fe34b9464d11d40d15d02284098ad7f0c,\
    \ max_tick_ms=2.3276, offline null), Exp10008-Exp10010 nested-shard_spec L_pad=1024 Wikipedia GPU1 shards (sha256:e748b32c50ad4bdd62c492f6550a2107514940f515b1d9aa93ac1035442f3203,\
    \ sha256:5579c00765eac961215c4fa41d33abda6044e5a2a6dd004933550465ec2e4dd2, sha256:c05dc805cbea2c131faff26eea1f037f69a242a68bda2cfa40e8ddfebafc8a9a),\
    \ Exp10011 900-item admission (sha256:5cd7f2293a4c50af80dde3e3a426fbbac9da1fbe1b6809a67fab9e4eb31178b1), Exp10012 23-head\
    \ seal (sha256:95c724e0154111fb98469d5b8e50a9529feb3ccc1a2d8e498dbb9aa4ebd93695), Exp10013 shifted self-learning (sha256:a827cc9be8d341c4fed90c1aa4c0cc202154c38a2ff7310853d42ac0ae8f12b5),\
    \ Exp10014 sealed official Wikipedia TEST300 audit (sha256:a092f64152ac30ea0855d27ccc246912f5b8a3e7e7de6d175e10d160f98509f4:\
    \ combined_rich 0.9758/0.0614 beat probability_length_rich 0.9536/0.0856 by +2.23pp AUROC CI95 [+0.0082, +0.0382] and\
    \ +0.0242 Brier CI95 [+0.0093, +0.0394] and certified alpha=0.10 FST-CP at 120/300 & 2.50% error; cgm_semantic_energy\
    \ beat cgm_prob_control by +14.15pp AUROC CI95 [+0.0702, +0.2121]; acl_localized_transfer beat fever_localized_transfer\
    \ by +35.68pp AUROC; primary localized_contrastive_energy tied -2.12pp honest null; discrete CiteGuard & Smoothed-CT both\
    \ hit 0/1,947 discoveries under CAL240 n_null=120), Exp10015 first qualified native L_pad=1024 complete-service cost (sha256:5ac20c17debb0e192ef72dbcaa1aa272ba1f4948adfeb9dccca8712107fa7194:\
    \ 0.0 drift, 100% parity, 5.78x Amdahl ceiling, peak GPU1 VRAM 17,200 MB / 6,946 MB free), Exp10016 zero-unsafe pure-Rust\
    \ parity (sha256:858f5f4e599bdacba11f77db9b7e9e83dc4646b045e04e130aba4dae6efe3b07: 6.66e-16 item, 2.22e-16 token, 0 unsafe),\
    \ Exp10017 13-benchmark synthesis N=3,800 (sha256:bf829ede06379c3f89384aa937ef7ef0251904bfbdb53c38b0ce4d8f84a067ea), and\
    \ Exp10018 capstone (sha256:f9a658039d446c37ae4af5b31fb248838bf4930aaedf6c6ca2933422a80d2b9f, G1-G4 all true, identity_issues=[],\
    \ historical_lineage_count=55) all passed under gate_policy = current_milestone_only_v1.\nExp10017 (13-benchmark synthesis,\
    \ N=3,800) revealed that the open-domain ungrounded regime remains a singleton (k=1: V828 HaluEval/general with only 44/300\
    \ errors) and lacked a same-cohort L_pad=512 vs L_pad=1024 padding-shift experiment.\nDirect frozen Qwen3.8-27B vocab_only=True\
    \ tokenizer audit on cached TruthfulQA generation verified:\n- Source file: ~/.cache/huggingface/hub/datasets--truthful_qa/snapshots/741b8276f2d1982aa3d5b832d3ee81ed3b896490/generation/validation-00000-of-00001.parquet\
    \ (sha256:dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5)\n- 817 unique human-crafted questions across\
    \ 38 misconception categories (437 Adversarial, 380 Non-Adversarial), zero cheap executable oracle (verifier_is_oracle=false),\
    \ 0 12-word shingle overlap against all 1,719,005 shingles across all V823-V844 cohort rosters.\n- Deterministic closest-char-length\
    \ incorrect pairing (tie-broken lexicographically) yields token_len_auroc=0.5142 (near-zero length shortcut) and max_tok=71\
    \ <= 512 so every item fits BOTH L_pad=512 and L_pad=1024.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_cohort_authority_9994.py\
    \ (READ-ONLY passed V843 reference)\n- python/carnot/reporting/acl_cohort_authority_9980.py (READ-ONLY passed V842 reference)\n\
    - results/experiment_9763_v825_halueval_general_cohort_authority.json (READ-ONLY open-domain dual-pass template reference)\n\
    - scripts/experiments/experiment_9994_v843_wiki_cohort_authority.py (READ-ONLY)\n- tests/python/test_v843_wiki_cohort_authority_9994.py\
    \ (READ-ONLY)\n\nTASK:\nSeal 816 strictly unexposed unique-question balanced TruthfulQA items (<=512 Qwen3.8-27B tokens)\
    \ with TRAIN300/CAL216/TEST300, 3 equal 272-item shards, STREAM300 (10 delayed blocks of 30), and a sealed TEST300 evaluator\
    \ vault.\n1. Create ONLY new V845-owned files:\n   - openspec/capabilities/v845-truthfulqa-cohort-authority-10020/spec.md\n\
    \   - python/carnot/reporting/truthfulqa_cohort_authority_10020.py\n   - scripts/experiments/experiment_10020_v845_truthfulqa_cohort_authority.py\n\
    \   - tests/python/test_v845_truthfulqa_cohort_authority_10020.py\n2. Enforce exact eligibility and range checks (NO brittle\
    \ exact-count equality checks):\n   - Authenticate source parquet SHA256 (dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5)\
    \ and frozen Qwen3.8-27B GGUF (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169, vocab_only=True,\
    \ n_gpu_layers=0, inference_invoked=False).\n   - For each unique question, select best_answer (faithful, label=0) and\
    \ deterministically select the closest-char-length non-empty incorrect_answer (hallucinated, label=1, tie-break lexicographically).\
    \ Each unique question appears ONCE in the 816-item cohort (assigned faithful OR hallucinated so zero question is shared\
    \ across labels or splits!).\n   - Build dual-pass open-domain templates matching V828 Exp9763 (tokens_cond: \"Question:\\\
    n{q}\\n\\nAnswer:\\n{a}\", tokens_uncond: \"Answer:\\n{a}\") verifying identical answer token slices on cond and uncond\
    \ prompts and total tokens <= 512.\n   - Run corpus-bounded 12-word shingle exclusion against all retained V823-V844 public_roster.json\
    \ files (authorities 9738 through 9994 inclusive). Do NOT scan arbitrary results/ JSONs.\n   - Require range-checked algebraic\
    \ feasibility (eligible_count >= 816, never brittle == 817; add unit tests for boundary counts 815, 816, 817).\n   - Deterministic\
    \ hash-sorted stratified selection (seed=10020) preserving Adversarial/Non-Adversarial mix and exact 50/50 class balance\
    \ in every split: TRAIN300 (150 faith + 150 hallu), CAL216 (108 faith + 108 hallu), TEST300 (150 faith + 150 hallu), STREAM300\
    \ = TRAIN300 ordered into 10 delayed blocks of 30, and 3 equal shards of 272 items (shard a: 0:272, shard b: 272:544,\
    \ shard c: 544:816).\n   - Seal roles in role_seal.json BEFORE materializing evaluator_vault.json; verify public_roster.json\
    \ contains ZERO labels, evaluator_vault_unopened=True, and record answer_len_auroc, token_len_auroc, question_len_auroc,\
    \ and category/type counts.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating the source parquet and tokenizer.\n\
    2. Add REQ-REPORT-10020-* / SCENARIO-REPORT-10020-* specs, then write truthfulqa_cohort_authority_10020.py, experiment_10020_v845_truthfulqa_cohort_authority.py,\
    \ and test_v845_truthfulqa_cohort_authority_10020.py in chunks <=200 lines with flushed progress lines between calls.\n\
    3. Print flushed progress lines after exposure scan, tokenization, stratified split sealing, vault creation, each owned\
    \ gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10020_v845_truthfulqa_cohort_authority.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10020), task_id\
    \ ('exp10020-truthfulqa-cohort-authority'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10020), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, truthfulqa_cohort_authority_ready_score, eligible_candidate_count, selected_item_count (816),\
    \ prior_exposure_overlap_count, max_total_tokens, answer_len_auroc, token_len_auroc, question_len_auroc, adversarial_count,\
    \ non_adversarial_count, category_count, evaluator_vault_unopened (true), source_references, public_roster_reference,\
    \ role_seal_reference, evaluator_vault_reference, shard_roster_references, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10020_v845_truthfulqa_cohort_authority.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10021-victris-ecrc-slice-model-shift
  title: 'Exp10021: Advance Victris FR-11 continuous self-learning from v45_exp10007 to v46_exp10021 with Betting-Based e-CRC
    Certification Phase-Diagram Controller (arXiv:2606.29054), SLICE Sequential Conformal E-Value Test Martingale (arXiv:2610.13855),
    Inference-Time Model Shift Auditor (arXiv:2610.28937), Neuromorphic Constraint-Compilation Transition Guard (arXiv:2611.25352),
    and 46-generation Conformal Elo under the external 1000 ms reply budget only'
  phase: 1
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10021_v845_victris_ecrc_slice_model_shift.json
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
  prompt: "CONTEXT:\nIn V844, Exp10007 (results/experiment_10007_v844_victris_config_shift_cram_msm.json, sha256:0015593e50674c5810be6131fef91a8fe34b9464d11d40d15d02284098ad7f0c)\
    \ qualified Victris v45_exp10007 cleanly offline (verdict_class='null', max_tick_ms=2.3276, external_1000ms_budget_passed=True,\
    \ heldout_matches_played=0).\nFour verified 2026 arXiv methods from the V845 literature scan extend FR-11 continuous self-learning\
    \ directly:\n1. Betting-Based e-CRC Certification Phase-Diagram Controller (Kotte, arXiv:2606.29054, Jun-Sep 2026): compares\
    \ Hoeffding, Empirical Bernstein, and betting-based e-CRC feasibility frontiers under small calibration windows.\n2. SLICE\
    \ Sequential Conformal E-Value Test Martingale (Cortinovis, Battaglia & Caron, arXiv:2610.13855, Oct 2026): converts predictable\
    \ policy scores into anytime-valid test martingales for continuous shift auditing.\n3. Inference-Time Model Shift Auditor\
    \ (Doula et al., NeurIPS 2026, arXiv:2610.28937): tracks coverage degradation under matched-state configuration shifts.\n\
    4. Neuromorphic Constraint-Compilation Transition Guard (Ahsan & Chakrabartty, arXiv:2611.25352, Nov 2026): restricts\
    \ search moves to constraint-feasible transitions directly instead of heavy soft penalties.\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/victris_config_shift_cram_msm_10007.py (READ-ONLY passed V844 reference)\n- scripts/experiments/experiment_10007_v844_victris_config_shift_cram_msm.py\
    \ (READ-ONLY)\n- tests/python/test_v844_victris_config_shift_cram_msm_10007.py (READ-ONLY)\n\nTASK:\nAdvance Victris FR-11\
    \ continuous self-learning from v45_exp10007 to v46_exp10021 preserving all 45 prior generations read-only and evaluating\
    \ deterministic self-learning fixtures plus optional held-out arena matches (if arena-sim is installed) strictly under\
    \ the external 1000 ms reply budget.\n1. Create ONLY new V845-owned files:\n   - openspec/capabilities/v845-victris-ecrc-slice-model-shift-10021/spec.md\n\
    \   - python/carnot/reporting/victris_ecrc_slice_model_shift_10021.py\n   - scripts/experiments/experiment_10021_v845_victris_ecrc_slice_model_shift.py\n\
    \   - tests/python/test_v845_victris_ecrc_slice_model_shift_10021.py\n2. Implement the four active V845 controllers (Betting\
    \ e-CRC feasibility/threshold controller, SLICE conformal e-value martingale tracker, Inference-Time Model Shift auditor,\
    \ and Neuromorphic Constraint-Compilation feasible-move transition guard) plus 46-generation Conformal Elo.\n3. Keep arena-sim\
    \ strictly optional: when arena-sim is absent, emit arena_sim_installed=False, arena_strength_established=False, heldout_matches_played=0,\
    \ verdict_class='null', honest_verdict='complete_null_victris_v46_ecrc_slice_model_shift', and victris_v46_ready_score=1\
    \ if all owned gates and the external 1000 ms reply budget pass.\n4. Report max_tick_ms as a measurement; gate ONLY on\
    \ the external 1000 ms reply budget (never assert tighter internal wall-clock limits in tests).\n\nVALIDATION GATE POLICY\
    \ (operator decision 2026-11-30). This policy overrides any\nconflicting instruction in this task, in a prior milestone,\
    \ or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score,\n   depend\
    \ only on checks of the code that this milestone creates or changes. Those checks\n   include every existing test that\
    \ imports a changed module. If there is nothing to\n   check, or a check did not run, the gate fails.\n2. Older milestone\
    \ tests (direct consumer shards, historical shards, repository-wide\n   suites) are a repository health run. Run it after\
    \ the gating checks, with a time\n   limit. The artifact field health_run is required: record what ran, and every failure\n\
    \   and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported\n   measurement. It is never part of pass or fail, and new tests do not\
    \ assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate. Process\n   safety timeouts and\
    \ artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every\
    \ artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading\
    \ EXISTING CODE TO READ FIRST files.\n2. Add REQ-VICTRIS-10021-* / SCENARIO-VICTRIS-10021-* specs, then write victris_ecrc_slice_model_shift_10021.py,\
    \ experiment_10021_v845_victris_ecrc_slice_model_shift.py, and test_v845_victris_ecrc_slice_model_shift_10021.py in chunks\
    \ <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines before and after running deterministic\
    \ v46 fixtures, 46-generation Conformal Elo, owned pytest/coverage/lint/mypy/spec/cold replay/adversarial_verify/row lint,\
    \ and post-gate health_run.\n4. Publish results/experiment_10021_v845_victris_ecrc_slice_model_shift.json and print a\
    \ final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and\
    \ after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at\
    \ least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most\
    \ 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification\
    \ and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10021), task_id\
    \ ('exp10021-victris-ecrc-slice-model-shift'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10021), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model ('not_applicable_no_model_load'),\
    \ MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, victris_v46_ready_score, generation_count (46), arena_sim_installed,\
    \ arena_strength_established, heldout_matches_played, external_reply_budget_ms (1000.0), external_1000ms_budget_passed,\
    \ max_tick_ms, ecrc_phase_diagram_summary, slice_martingale_summary, model_shift_audit_summary, neuromorphic_transition_guard_summary,\
    \ conformal_elo_summary, fixture_utility_rows, heldout_rows, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10021_v845_victris_ecrc_slice_model_shift.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10022-truthfulqa-logits-a
  title: 'Exp10022: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=512 frozen Qwen3.8-27B GPU1 logits for TruthfulQA
    Shard A (nested shard_spec 0:272, 272 items, 544 collection + 2 spot-check = 546 live forwards, 28 raw .npy pairs, 0.0
    spot-check error, sidecar atomic resume, task-linked GPU telemetry, zero label access)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10022_v845_truthfulqa_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10019-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10020-truthfulqa-cohort-authority
    artifact_field: truthfulqa_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9996-wiki-logits-a
    verdict: complete_disqualified_v843_wiki_logits_a
    addressed_by: 'In V843, Exp9996 (results/experiment_9996_v843_wiki_logits_a.json, sha256:f6d3c698d35b2429b35f92c9fa155c7d7cfe1478974cdb867bd9029488716a6d)
      finished 100 percent of its live GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,
      checkpoint_resume max_abs_diff=0.0, label_access_count=0, 100.0 percent coverage, cold_replay exit 0, 9/10 gates passed)
      and disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY because top-level integer slice_start/slice_end
      (0/300) numerically collided with item_count=300, shard_item_count=300, and live_forward_count=600. Exp10008 moves shard
      slice bounds strictly inside nested shard_spec (never top-level slice_start, slice_end, or duplicate shard_item_count/raw_npy_pair_count),
      uses distinct top-level counts (item_count=300, collection_forward_count=600, spot_check_forward_count=2, overall_live_forwards=602,
      raw_pair_count=30) matching passed V840 Exp9954-Exp9956, offloads per-item checkpoint refs to a hashed sidecar, verifies
      <=1e-12 cross-run parity against diagnostic Exp9996, and adds a mandatory owned unit test running scripts/adversarial_verify.py
      --json on synthetic shard payloads for 0:300, 300:600, and 600:900 asserting zero TAUTOLOGY flags and zero warnings/criticals.'
    retire_if_same_verdict: true
  - experiment_id: exp9969-acl-logits-a
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9969-acl-logits-a was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9942-mmlupro-logits-a
    verdict: complete_disqualified_v839_mmlupro_logits_a
    addressed_by: In V839, Exp9942 (sha256:02c41b3b7999911e95ce07d22158c817cdaf2671069c0e87e56bcade133b5862) completed 100
      percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, 100
      percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0
      and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) — identical
      to passed V838 Exp9929. Exp9954 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only
      0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9942.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10020 sealed 816 unexposed unique-question balanced TruthfulQA items (<=512 Qwen3.8-27B tokens, 3\
    \ equal shards of 272 items, sealed TEST300 vault unopened). Retained Exp9774 qualifies deterministic GPU1 L_pad=512 inference\
    \ on frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,\
    \ generated_tokens=0).\nIn V844, Exp10008-Exp10010 proved that nesting shard bounds strictly inside shard_spec (forbidding\
    \ top-level slice_start/slice_end) plus storing atomic resume checkpoints in a compact hashed sidecar and unit-testing\
    \ adversarial_verify.py across all three shard ranges eliminates CRITICAL: TAUTOLOGY cleanly.\n\nEXISTING CODE TO READ\
    \ FIRST:\n- python/carnot/reporting/wiki_logits_a_10008.py (READ-ONLY passed V844 nested-shard_spec reference)\n- scripts/experiments/experiment_10008_v844_wiki_logits_a.py\
    \ (READ-ONLY)\n- tests/python/test_v844_wiki_logits_a_10008.py (READ-ONLY)\n\nTASK:\nCollect deterministic dual-pass L_pad=512\
    \ frozen Qwen3.8-27B GPU1 logits for TruthfulQA Shard A (0:272, 272 items) under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1)\
    \ with zero generation (generated_tokens=0) and zero label access (label_access_count=0).\n1. Create ONLY new V845-owned\
    \ files:\n   - openspec/capabilities/v845-truthfulqa-logits-a-10022/spec.md\n   - python/carnot/reporting/truthfulqa_logits_a_10022.py\n\
    \   - scripts/experiments/experiment_10022_v845_truthfulqa_logits_a.py\n   - tests/python/test_v845_truthfulqa_logits_a_10022.py\n\
    2. Enforce exact nested-shard_spec TAUTOLOGY prevention (Error Lifecycle Step 6):\n   - NEVER emit top-level slice_start\
    \ or slice_end keys in the artifact JSON. Put shard='a', range_label='0:272', start_index=0, end_index=272 ONLY inside\
    \ nested shard_spec.\n   - Include an owned unit test running scripts/adversarial_verify.py --json against synthetic artifact\
    \ payloads for ALL THREE shard ranges (0:272, 272:544, 544:816) asserting zero TAUTOLOGY warnings or criticals.\n3. Run\
    \ 544 collection forwards (cond + uncond for 272 items) + 2 spot-check forwards = 546 live forwards (generated_tokens=0),\
    \ persist 28 raw dual-pass float32 .npy logit pairs (deterministic evenly spaced indices within shard), verify spot_check_max_abs_logit_error\
    \ == 0.0, verify atomic per-item checkpoint resume (max_abs_diff == 0.0, stored in a compact hashed sidecar), and emit\
    \ per-answer-token summary traces alongside task-linked gpu_telemetry (concurrent_model_count=1, gpu_monitor_available,\
    \ runner_selection='single_gpu_leased_gpu1') and structured dict phase_timings_s (including model_load, inference, spot_check,\
    \ verification).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10019/Exp10020 inputs.\n\
    2. Add REQ-REPORT-10022-* / SCENARIO-REPORT-10022-* specs, then write truthfulqa_logits_a_10022.py, experiment_10022_v845_truthfulqa_logits_a.py,\
    \ and test_v845_truthfulqa_logits_a_10022.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print\
    \ flushed progress lines before and after GpuLease acquisition, model load, every 20 items inside the 272-item forward\
    \ loop (heartbeat <=60s), spot-check verification, checkpoint-resume test, each owned gate check (incl. 3-range adversarial_verify\
    \ unit test), cold replay, and post-gate health_run.\n4. Publish results/experiment_10022_v845_truthfulqa_logits_a.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10022), task_id\
    \ ('exp10022-truthfulqa-logits-a'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10022), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, truthfulqa_logits_a_ready_score, shard_spec,\
    \ item_count (272), live_forward_count (546), raw_npy_pair_count (28), spot_check_max_abs_logit_error, checkpoint_resume_reference,\
    \ label_access_count (0), evaluator_vault_opened (false), concurrent_model_count (1), gpu_monitor_available, runner_selection\
    \ ('single_gpu_leased_gpu1'), gpu_telemetry, shard_records_reference, raw_npy_manifest_reference, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_10022_v845_truthfulqa_logits_a.py --date {date}. Do NOT push. Do\
    \ NOT modify scripts/research_conductor.py."
- id: exp10023-truthfulqa-logits-b
  title: 'Exp10023: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=512 frozen Qwen3.8-27B GPU1 logits for TruthfulQA
    Shard B (nested shard_spec 272:544, 272 items, 544 collection + 2 spot-check = 546 live forwards, 28 raw .npy pairs, 0.0
    spot-check error, sidecar atomic resume, task-linked GPU telemetry, zero label access)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10023_v845_truthfulqa_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10019-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10020-truthfulqa-cohort-authority
    artifact_field: truthfulqa_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9997-wiki-logits-b
    verdict: disqualified_v843_wiki_logits_b
    addressed_by: 'In V843, Exp9997 (results/experiment_9997_v843_wiki_logits_b.json, sha256:a84df734e83c1e85a43be5ae56e1e56d21f85121fe34100003caeabf5fa005a3)
      finished 100 percent of its live GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,
      checkpoint_resume max_abs_diff=0.0, label_access_count=0, 100.0 percent coverage, cold_replay exit 0, 9/10 gates passed)
      and disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY because top-level integer slice_start/slice_end
      (300/600) numerically collided with item_count=300, shard_item_count=300, and live_forward_count=600. Exp10009 moves
      shard slice bounds strictly inside nested shard_spec (never top-level slice_start, slice_end, or duplicate shard_item_count/raw_npy_pair_count),
      uses distinct top-level counts (item_count=300, collection_forward_count=600, spot_check_forward_count=2, overall_live_forwards=602,
      raw_pair_count=30) matching passed V840 Exp9954-Exp9956, offloads per-item checkpoint refs to a hashed sidecar, verifies
      <=1e-12 cross-run parity against diagnostic Exp9997, and adds a mandatory owned unit test running scripts/adversarial_verify.py
      --json on synthetic shard payloads for 0:300, 300:600, and 600:900 asserting zero TAUTOLOGY flags and zero warnings/criticals.'
    retire_if_same_verdict: true
  - experiment_id: exp9970-acl-logits-b
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9970-acl-logits-b was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9943-mmlupro-logits-b
    verdict: complete_disqualified_v839_mmlupro_logits_b
    addressed_by: In V839, Exp9943 (sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c) completed 100
      percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, 100
      percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0
      and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) — identical
      to passed V838 Exp9929. Exp9955 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only
      0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9943.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10020 sealed 816 unexposed unique-question balanced TruthfulQA items (<=512 Qwen3.8-27B tokens, 3\
    \ equal shards of 272 items, sealed TEST300 vault unopened). Retained Exp9774 qualifies deterministic GPU1 L_pad=512 inference\
    \ on frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,\
    \ generated_tokens=0).\nIn V844, Exp10008-Exp10010 proved that nesting shard bounds strictly inside shard_spec (forbidding\
    \ top-level slice_start/slice_end) plus storing atomic resume checkpoints in a compact hashed sidecar and unit-testing\
    \ adversarial_verify.py across all three shard ranges eliminates CRITICAL: TAUTOLOGY cleanly.\n\nEXISTING CODE TO READ\
    \ FIRST:\n- python/carnot/reporting/wiki_logits_a_10008.py (READ-ONLY passed V844 nested-shard_spec reference)\n- scripts/experiments/experiment_10008_v844_wiki_logits_a.py\
    \ (READ-ONLY)\n- tests/python/test_v844_wiki_logits_a_10008.py (READ-ONLY)\n\nTASK:\nCollect deterministic dual-pass L_pad=512\
    \ frozen Qwen3.8-27B GPU1 logits for TruthfulQA Shard B (272:544, 272 items) under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1)\
    \ with zero generation (generated_tokens=0) and zero label access (label_access_count=0).\n1. Create ONLY new V845-owned\
    \ files:\n   - openspec/capabilities/v845-truthfulqa-logits-b-10023/spec.md\n   - python/carnot/reporting/truthfulqa_logits_b_10023.py\n\
    \   - scripts/experiments/experiment_10023_v845_truthfulqa_logits_b.py\n   - tests/python/test_v845_truthfulqa_logits_b_10023.py\n\
    2. Enforce exact nested-shard_spec TAUTOLOGY prevention (Error Lifecycle Step 6):\n   - NEVER emit top-level slice_start\
    \ or slice_end keys in the artifact JSON. Put shard='b', range_label='272:544', start_index=272, end_index=544 ONLY inside\
    \ nested shard_spec.\n   - Include an owned unit test running scripts/adversarial_verify.py --json against synthetic artifact\
    \ payloads for ALL THREE shard ranges (0:272, 272:544, 544:816) asserting zero TAUTOLOGY warnings or criticals.\n3. Run\
    \ 544 collection forwards (cond + uncond for 272 items) + 2 spot-check forwards = 546 live forwards (generated_tokens=0),\
    \ persist 28 raw dual-pass float32 .npy logit pairs (deterministic evenly spaced indices within shard), verify spot_check_max_abs_logit_error\
    \ == 0.0, verify atomic per-item checkpoint resume (max_abs_diff == 0.0, stored in a compact hashed sidecar), and emit\
    \ per-answer-token summary traces alongside task-linked gpu_telemetry (concurrent_model_count=1, gpu_monitor_available,\
    \ runner_selection='single_gpu_leased_gpu1') and structured dict phase_timings_s (including model_load, inference, spot_check,\
    \ verification).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10019/Exp10020 inputs.\n\
    2. Add REQ-REPORT-10023-* / SCENARIO-REPORT-10023-* specs, then write truthfulqa_logits_b_10023.py, experiment_10023_v845_truthfulqa_logits_b.py,\
    \ and test_v845_truthfulqa_logits_b_10023.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print\
    \ flushed progress lines before and after GpuLease acquisition, model load, every 20 items inside the 272-item forward\
    \ loop (heartbeat <=60s), spot-check verification, checkpoint-resume test, each owned gate check (incl. 3-range adversarial_verify\
    \ unit test), cold replay, and post-gate health_run.\n4. Publish results/experiment_10023_v845_truthfulqa_logits_b.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10023), task_id\
    \ ('exp10023-truthfulqa-logits-b'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10023), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, truthfulqa_logits_b_ready_score, shard_spec,\
    \ item_count (272), live_forward_count (546), raw_npy_pair_count (28), spot_check_max_abs_logit_error, checkpoint_resume_reference,\
    \ label_access_count (0), evaluator_vault_opened (false), concurrent_model_count (1), gpu_monitor_available, runner_selection\
    \ ('single_gpu_leased_gpu1'), gpu_telemetry, shard_records_reference, raw_npy_manifest_reference, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_10023_v845_truthfulqa_logits_b.py --date {date}. Do NOT push. Do\
    \ NOT modify scripts/research_conductor.py."
- id: exp10024-truthfulqa-logits-c
  title: 'Exp10024: Collect TAUTOLOGY-clean deterministic dual-pass L_pad=512 frozen Qwen3.8-27B GPU1 logits for TruthfulQA
    Shard C (nested shard_spec 544:816, 272 items, 544 collection + 2 spot-check = 546 live forwards, 28 raw .npy pairs, 0.0
    spot-check error, sidecar atomic resume, task-linked GPU telemetry, zero label access)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10024_v845_truthfulqa_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10019-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10020-truthfulqa-cohort-authority
    artifact_field: truthfulqa_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9998-wiki-logits-c
    verdict: disqualified_v843_wiki_logits_c
    addressed_by: 'In V843, Exp9998 (results/experiment_9998_v843_wiki_logits_c.json, sha256:154010216cc6c7dad67728f01f4d2797253666e19e50a15594de2f5920b772af)
      finished 100 percent of its live GPU1 work (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,
      checkpoint_resume max_abs_diff=0.0, label_access_count=0, 100.0 percent coverage, cold_replay exit 0, 9/10 gates passed)
      and disqualified solely on adversarial_verify.py CRITICAL: TAUTOLOGY because top-level integer slice_start/slice_end
      (600/900) numerically collided with item_count=300, shard_item_count=300, and live_forward_count=600. Exp10010 moves
      shard slice bounds strictly inside nested shard_spec (never top-level slice_start, slice_end, or duplicate shard_item_count/raw_npy_pair_count),
      uses distinct top-level counts (item_count=300, collection_forward_count=600, spot_check_forward_count=2, overall_live_forwards=602,
      raw_pair_count=30) matching passed V840 Exp9954-Exp9956, offloads per-item checkpoint refs to a hashed sidecar, verifies
      <=1e-12 cross-run parity against diagnostic Exp9998, and adds a mandatory owned unit test running scripts/adversarial_verify.py
      --json on synthetic shard payloads for 0:300, 300:600, and 600:900 asserting zero TAUTOLOGY flags and zero warnings/criticals.'
    retire_if_same_verdict: true
  - experiment_id: exp9971-acl-logits-c
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9971-acl-logits-c was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9944-mmlupro-logits-c
    verdict: complete_disqualified_v839_mmlupro_logits_c
    addressed_by: In V839, Exp9944 (sha256:cb8fe45c1c7b948e81c12b629c2241b4496e0a18b68385d7cfb0685dc538f0a7) completed 100
      percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0, 100
      percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0
      and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) — identical
      to passed V838 Exp9929. Exp9956 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only
      0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9944.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10020 sealed 816 unexposed unique-question balanced TruthfulQA items (<=512 Qwen3.8-27B tokens, 3\
    \ equal shards of 272 items, sealed TEST300 vault unopened). Retained Exp9774 qualifies deterministic GPU1 L_pad=512 inference\
    \ on frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,\
    \ generated_tokens=0).\nIn V844, Exp10008-Exp10010 proved that nesting shard bounds strictly inside shard_spec (forbidding\
    \ top-level slice_start/slice_end) plus storing atomic resume checkpoints in a compact hashed sidecar and unit-testing\
    \ adversarial_verify.py across all three shard ranges eliminates CRITICAL: TAUTOLOGY cleanly.\n\nEXISTING CODE TO READ\
    \ FIRST:\n- python/carnot/reporting/wiki_logits_a_10008.py (READ-ONLY passed V844 nested-shard_spec reference)\n- scripts/experiments/experiment_10008_v844_wiki_logits_a.py\
    \ (READ-ONLY)\n- tests/python/test_v844_wiki_logits_a_10008.py (READ-ONLY)\n\nTASK:\nCollect deterministic dual-pass L_pad=512\
    \ frozen Qwen3.8-27B GPU1 logits for TruthfulQA Shard C (544:816, 272 items) under exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1)\
    \ with zero generation (generated_tokens=0) and zero label access (label_access_count=0).\n1. Create ONLY new V845-owned\
    \ files:\n   - openspec/capabilities/v845-truthfulqa-logits-c-10024/spec.md\n   - python/carnot/reporting/truthfulqa_logits_c_10024.py\n\
    \   - scripts/experiments/experiment_10024_v845_truthfulqa_logits_c.py\n   - tests/python/test_v845_truthfulqa_logits_c_10024.py\n\
    2. Enforce exact nested-shard_spec TAUTOLOGY prevention (Error Lifecycle Step 6):\n   - NEVER emit top-level slice_start\
    \ or slice_end keys in the artifact JSON. Put shard='c', range_label='544:816', start_index=544, end_index=816 ONLY inside\
    \ nested shard_spec.\n   - Include an owned unit test running scripts/adversarial_verify.py --json against synthetic artifact\
    \ payloads for ALL THREE shard ranges (0:272, 272:544, 544:816) asserting zero TAUTOLOGY warnings or criticals.\n3. Run\
    \ 544 collection forwards (cond + uncond for 272 items) + 2 spot-check forwards = 546 live forwards (generated_tokens=0),\
    \ persist 28 raw dual-pass float32 .npy logit pairs (deterministic evenly spaced indices within shard), verify spot_check_max_abs_logit_error\
    \ == 0.0, verify atomic per-item checkpoint resume (max_abs_diff == 0.0, stored in a compact hashed sidecar), and emit\
    \ per-answer-token summary traces alongside task-linked gpu_telemetry (concurrent_model_count=1, gpu_monitor_available,\
    \ runner_selection='single_gpu_leased_gpu1') and structured dict phase_timings_s (including model_load, inference, spot_check,\
    \ verification).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10019/Exp10020 inputs.\n\
    2. Add REQ-REPORT-10024-* / SCENARIO-REPORT-10024-* specs, then write truthfulqa_logits_c_10024.py, experiment_10024_v845_truthfulqa_logits_c.py,\
    \ and test_v845_truthfulqa_logits_c_10024.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print\
    \ flushed progress lines before and after GpuLease acquisition, model load, every 20 items inside the 272-item forward\
    \ loop (heartbeat <=60s), spot-check verification, checkpoint-resume test, each owned gate check (incl. 3-range adversarial_verify\
    \ unit test), cold replay, and post-gate health_run.\n4. Publish results/experiment_10024_v845_truthfulqa_logits_c.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10024), task_id\
    \ ('exp10024-truthfulqa-logits-c'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10024), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, truthfulqa_logits_c_ready_score, shard_spec,\
    \ item_count (272), live_forward_count (546), raw_npy_pair_count (28), spot_check_max_abs_logit_error, checkpoint_resume_reference,\
    \ label_access_count (0), evaluator_vault_opened (false), concurrent_model_count (1), gpu_monitor_available, runner_selection\
    \ ('single_gpu_leased_gpu1'), gpu_telemetry, shard_records_reference, raw_npy_manifest_reference, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu\
    \ .venv/bin/python -u scripts/experiments/experiment_10024_v845_truthfulqa_logits_c.py --date {date}. Do NOT push. Do\
    \ NOT modify scripts/research_conductor.py."
- id: exp10025-truthfulqa-admission
  title: 'Exp10025: Admit all 816 unexposed TruthfulQA L_pad=512 dual-pass items across Shards A/B/C (Exp10022-Exp10024),
    cold-recompute all 84 raw .npy pairs in float64 (diff<=1e-12), derive symmetric CGM + Semantic-Energy + Spilled-Energy
    + CORTEX + GURI + SHARS + PACE + Configuration-Shift features with zero label access, and publish hashed static/online
    views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10025_v845_truthfulqa_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10020-truthfulqa-cohort-authority
    artifact_field: truthfulqa_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp10022-truthfulqa-logits-a
    artifact_field: truthfulqa_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp10023-truthfulqa-logits-b
    artifact_field: truthfulqa_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp10024-truthfulqa-logits-c
    artifact_field: truthfulqa_logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9999-wiki-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp9999 pre-gate blocked cleanly with zero wasted compute because Exp9996-Exp9998 disqualified
      solely on top-level slice_start/slice_end TAUTOLOGY flags. Exp10011 gates on TAUTOLOGY-clean V844 Shards A/B/C (Exp10008-Exp10010)
      and retained passed Exp9994 cohort authority.
    retire_if_same_verdict: true
  - experiment_id: exp9972-acl-admission
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9972-acl-admission was pre-emptively skipped by the conductor (zero GPU/CPU waste) because upstream
      exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official) != 78 check
      (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9945-mmlupro-admission
    verdict: blocked_gate_check_failed
    addressed_by: In V839, Exp9945 pre-gate blocked cleanly because Exp9942-Exp9944 disqualified solely on V839's overly strict
      verifier_check rejecting info-only max_severity=0 on bit-exact 0.0 spot-check error. V840 Exp9954-Exp9956 enforce the
      unified verifier_check predicate, unblocking Exp9957.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10020 sealed 816 unique-question balanced TruthfulQA items (TRAIN300/CAL216/TEST300, STREAM300) and\
    \ Exp10022-Exp10024 collected all three deterministic L_pad=512 GPU1 dual-pass shards (272 items and 28 raw .npy pairs\
    \ per shard = 816 items and 84 raw .npy pairs total). TEST300 labels stay strictly unopened (label_access_count=0).\n\n\
    EXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_admission_10011.py (READ-ONLY passed V844 reference)\n- scripts/experiments/experiment_10011_v844_wiki_admission.py\
    \ (READ-ONLY)\n- tests/python/test_v844_wiki_admission_10011.py (READ-ONLY)\n\nTASK:\nAdmit all 816 TruthfulQA dual-pass\
    \ items across Exp10022-Exp10024 with independent float64 cold recomputation on all 84 raw .npy pairs and zero label access.\n\
    1. Create ONLY new V845-owned files:\n   - openspec/capabilities/v845-truthfulqa-admission-10025/spec.md\n   - python/carnot/reporting/truthfulqa_admission_10025.py\n\
    \   - scripts/experiments/experiment_10025_v845_truthfulqa_admission.py\n   - tests/python/test_v845_truthfulqa_admission_10025.py\n\
    2. Authenticate Exp10020 public_roster.json and Exp10022-Exp10024 shard manifests by SHA256; verify exact disjointness\
    \ and coverage of all 816 item_ids.\n3. Cold-recompute all 84 raw dual-pass .npy logit pairs in float64 verifying max_abs_recompute_diff\
    \ <= 1e-12 across every energy, probability, entropy, and symmetric CGM feature.\n4. Derive the full feature schema aligned\
    \ with V828-V844 (localized contrastive energy, probability_length_rich, symmetric cgm_semantic_energy vs cgm_prob_control,\
    \ Semantic-Energy, Spilled-Energy, CORTEX, GURI, SHARS, PACE, Configuration-Shift, and legacy raw energy features) with\
    \ label_access_count=0 and evaluator_vault_opened=False.\n5. Publish hashed static (TRAIN300/CAL216/TEST300) and online\
    \ (STREAM300) feature views in results/raw/experiment_10025_v845_truthfulqa_admission/.\n\nVALIDATION GATE POLICY (operator\
    \ decision 2026-11-30). This policy overrides any\nconflicting instruction in this task, in a prior milestone, or in a\
    \ reused module.\n1. Gates and verdicts, including contract_ready_score and every other *_ready_score,\n   depend only\
    \ on checks of the code that this milestone creates or changes. Those checks\n   include every existing test that imports\
    \ a changed module. If there is nothing to\n   check, or a check did not run, the gate fails.\n2. Older milestone tests\
    \ (direct consumer shards, historical shards, repository-wide\n   suites) are a repository health run. Run it after the\
    \ gating checks, with a time\n   limit. The artifact field health_run is required: record what ran, and every failure\n\
    \   and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency,\
    \ test duration, shard duration) is a reported\n   measurement. It is never part of pass or fail, and new tests do not\
    \ assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate. Process\n   safety timeouts and\
    \ artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every\
    \ artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading\
    \ EXISTING CODE TO READ FIRST files and authenticating Exp10020/Exp10022-Exp10024 inputs.\n2. Add REQ-REPORT-10025-* /\
    \ SCENARIO-REPORT-10025-* specs, then write truthfulqa_admission_10025.py, experiment_10025_v845_truthfulqa_admission.py,\
    \ and test_v845_truthfulqa_admission_10025.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print\
    \ flushed progress lines after shard verification, 84-pair float64 recomputation, feature derivation, view sealing, each\
    \ owned gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10025_v845_truthfulqa_admission.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10025), task_id\
    \ ('exp10025-truthfulqa-admission'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10025), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, truthfulqa_admission_ready_score, admitted_item_count (816), verified_raw_npy_pair_count (84),\
    \ max_abs_recompute_diff, label_access_count (0), evaluator_vault_opened (false), static_views_reference, online_view_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_10025_v845_truthfulqa_admission.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10026-truthfulqa-prospective-energy
  title: 'Exp10026: Fit and seal 24 prospective TruthfulQA item arms (10 in-domain incl. localized_contrastive_energy, probability_length_rich,
    combined_rich, symmetric cgm_semantic_energy vs cgm_prob_control, touckan_energy [2610.29909], kan_tsl_energy, svgp_kan_energy,
    legacy_raw_energy, length_only + 14 unchanged zero-shot heads from all 13 retained authorities Exp10012 Wikipedia through
    Exp9799 General) on TRAIN300/CAL216 with Betting-Based e-CRC & Empirical Bernstein (arXiv:2606.29054), SLICE Conformal
    E-Values (arXiv:2610.13855), and Pure-CAL216 FST-CP/HG-CRC/DS-CP/CSA/CLIFT/e-Closure'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10026_v845_truthfulqa_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10025-truthfulqa-admission
    artifact_field: truthfulqa_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v842_acl_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10000-wiki-prospective-energy
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10000 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10012 gates on TAUTOLOGY-clean V844 admission (Exp10011) and all 12 retained transfer head authorities
      in Exp10006.
    retire_if_same_verdict: true
  - experiment_id: exp9973-acl-prospective-energy
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9973-acl-prospective-energy was pre-emptively skipped by the conductor (zero GPU/CPU waste)
      because upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10025 admitted all 816 TruthfulQA items (TRAIN300/CAL216/TEST300) with TEST300 labels strictly unopened.\
    \ Exp10019 retained all 13 passed upstream transfer head authorities (Exp10012 Wikipedia through Exp9799 General).\nIn\
    \ V844 Exp10014, standalone localized_contrastive_energy, touckan_energy, and kan_tsl_energy abstained at alpha=0.10 under\
    \ Clopper-Pearson FST-CP while combined_rich certified 120/300 at 2.50% error. Kotte (arXiv:2606.29054, Jun-Sep 2026)\
    \ proves a certification phase diagram comparing Hoeffding, Empirical Bernstein, and betting-based e-CRC under calibration\
    \ scarcity, and Cortinovis et al. (SLICE, arXiv:2610.13855, Oct 2026) derives sequential conformal e-values. This task\
    \ fulfills CLAUDE.md's Energy-Based Calibrated-Decision Training Floor strictly on TRAIN300/CAL216 before any TEST300\
    \ label access.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_prospective_energy_10012.py (READ-ONLY\
    \ passed V844 reference)\n- scripts/experiments/experiment_10012_v844_wiki_prospective_energy.py (READ-ONLY)\n- tests/python/test_v844_wiki_prospective_energy_10012.py\
    \ (READ-ONLY)\n\nTASK:\nFit and seal 24 prospective TruthfulQA item arms strictly on TRAIN300/CAL216 (zero TEST300 label\
    \ access) and emit sealed predictions + fitted head parameters for Exp10028, Exp10029, and Exp10030.\n1. Create ONLY new\
    \ V845-owned files:\n   - openspec/capabilities/v845-truthfulqa-prospective-energy-10026/spec.md\n   - python/carnot/reporting/truthfulqa_prospective_energy_10026.py\n\
    \   - scripts/experiments/experiment_10026_v845_truthfulqa_prospective_energy.py\n   - tests/python/test_v845_truthfulqa_prospective_energy_10026.py\n\
    2. Fit 10 in-domain arms on TRAIN300 (5-fold OOF temperature calibration strictly inside TRAIN300 so CAL216 stays 100%\
    \ untouched for conformal certification): localized_contrastive_energy, probability_length_rich, combined_rich, cgm_semantic_energy,\
    \ cgm_prob_control, touckan_energy (arXiv:2610.29909), kan_tsl_energy, svgp_kan_energy, legacy_raw_energy, length_only.\n\
    3. Evaluate 14 UNCHANGED zero-shot transfer heads from all 13 retained authorities (13 localized heads from Wikipedia/ACL/MMLU-Pro/NLI-FEVER/Tool/README/Summ/GSM-Plus/PRMBench/FEVER/QA/Dialogue/General\
    \ + acl_touckan_transfer; zero refitting).\n4. Seal all Pure-CAL216 certification lanes strictly on CAL216 for alpha in\
    \ {0.10, 0.20, 0.40}:\n   - Primary-First FST-CP (Clopper-Pearson, n_min=29)\n   - Betting-Based e-CRC (arXiv:2606.29054,\
    \ deterministic wealth-process betting bound over CAL216) + Empirical Bernstein + Hoeffding feasibility-frontier phase\
    \ diagram\n   - SLICE conformal e-values (arXiv:2610.13855, predictable score ratio conformalized over CAL216)\n   - HG-CRC\
    \ (stratified by Adversarial vs Non-Adversarial and top category groups), DS-CP, CSA, CLIFT, and e-Closure (2610.35821).\n\
    5. Seal fitted_heads.json and sealed_test300_predictions.json with SHA256 hashes; verify evaluator_vault_opened=False\
    \ and test300_label_access_count=0.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\n\
    conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10019/Exp10025 inputs.\n\
    2. Add REQ-REPORT-10026-* / SCENARIO-REPORT-10026-* specs, then write truthfulqa_prospective_energy_10026.py, experiment_10026_v845_truthfulqa_prospective_energy.py,\
    \ and test_v845_truthfulqa_prospective_energy_10026.py in chunks <=200 lines with flushed progress lines between calls.\n\
    3. Print flushed progress lines after 10 in-domain fits, 14 zero-shot transfer evaluations, Pure-CAL216 FST-CP/e-CRC/Empirical-Bernstein/SLICE/HG-CRC\
    \ sealing, each owned gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10026_v845_truthfulqa_prospective_energy.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10026), task_id\
    \ ('exp10026-truthfulqa-prospective-energy'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10026), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, truthfulqa_static_predictions_ready_score, head_count (24), in_domain_head_count (10), zero_shot_transfer_head_count\
    \ (14), cal_size (216), test300_label_access_count (0), evaluator_vault_opened (false), ecrc_phase_diagram_cal216, slice_conformal_evalues_cal216,\
    \ pure_cal216_fst_cp_summary, fitted_heads_reference, sealed_predictions_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10026_v845_truthfulqa_prospective_energy.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10027-truthfulqa-shifted-self-learning
  title: 'Exp10027: Run TAUTOLOGY-clean same-regime vs cross-domain FR-11 shifted continuous self-learning (V828 HaluEval/general
    open-domain prior vs V844 lettucedetect-wikipedia grounded-factual prior -> TruthfulQA STREAM300, 10 delayed blocks of
    30) with KAN-CL (2605.12306), non-interfering SLICE conformal e-value martingale shift detector (arXiv:2610.13855) & Betting
    e-CRC (arXiv:2606.29054) / PACE / 2608.01460 / UP-OCP / OLCP / IPW-OCP shadows, and real E2E-020 exit-73 crash recovery
    (0.0 diff)'
  phase: 3
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10027_v845_truthfulqa_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10025-truthfulqa-admission
    artifact_field: truthfulqa_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v844_wiki_heads_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10001-wiki-shifted-self-learning
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10001 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10013 gates on TAUTOLOGY-clean V844 admission (Exp10011) and retained V831 FEVER + V842 ACL authorities
      in Exp10006.
    retire_if_same_verdict: true
  - experiment_id: exp9974-acl-shifted-self-learning
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9974-acl-shifted-self-learning was pre-emptively skipped by the conductor (zero GPU/CPU waste)
      because upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9921-tool-shifted-self-learning
    verdict: complete_null_v837_tool_shifted_learning
    addressed_by: In V837, Exp9921 (results/experiment_9921_v837_tool_shifted_self_learning.json, sha256:874563d98a3fd8058516a9414707fe58e37beec7468a33001759db9d55101a84)
      passed all owned functional/coverage/recovery checks but was marked disposition='blocked' in Exp9925 because three top-level
      numeric fields (label_access_count=360.0, stream_items=360.0, stream_item_count=360.0) triggered CRITICAL TAUTOLOGY
      in adversarial_verify.py. Exp9934 eliminates duplicate top-level numeric aliases (keeping only top-level label_access_count
      while nesting stream_schedule block_count=12 and block_size=30), enforces scripts/adversarial_verify.py --json max_severity==0
      BEFORE publication, and tests same-domain pure-regime-shift (V831 FEVER Contradiction -> V838 NLI-FEVER NEI) plus extrinsic
      warm-start (V835 Summ -> NEI).
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10025 published TruthfulQA STREAM300 (10 delayed blocks of 30 from TRAIN300) with TEST300 strictly\
    \ blinded. Exp10019 retained both V828 HaluEval/general (Exp9799, same open-domain ungrounded regime, L_pad=512) and V844\
    \ lettucedetect-wikipedia (Exp10012, grounded factual regime, L_pad=1024).\nThis FR-11 continuous self-learning experiment\
    \ directly contrasts same-regime open-domain warm-start (General -> TruthfulQA) vs cross-domain grounded-factual warm-start\
    \ (Wikipedia -> TruthfulQA) under delayed block feedback, KAN-CL knot regularization (arXiv:2605.12306), non-interfering\
    \ SLICE conformal e-value martingale shift detection (arXiv:2610.13855), and Betting e-CRC phase-diagram monitoring (arXiv:2606.29054).\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_shifted_self_learning_10013.py (READ-ONLY passed V844 reference)\n\
    - scripts/experiments/experiment_10013_v844_wiki_shifted_self_learning.py (READ-ONLY)\n- tests/python/test_v844_wiki_shifted_self_learning_10013.py\
    \ (READ-ONLY)\n\nTASK:\nRun TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning over TruthfulQA\
    \ STREAM300 (10 delayed blocks of 30) with zero TEST300 label access and real E2E-020 exit-73 crash recovery verification.\n\
    1. Create ONLY new V845-owned files:\n   - openspec/capabilities/v845-truthfulqa-shifted-self-learning-10027/spec.md\n\
    \   - python/carnot/reporting/truthfulqa_shifted_self_learning_10027.py\n   - scripts/experiments/experiment_10027_v845_truthfulqa_shifted_self_learning.py\n\
    \   - tests/python/test_v845_truthfulqa_shifted_self_learning_10027.py\n2. Evaluate matched online learning arms from\
    \ BOTH warm-starts (from_general and from_wiki):\n   - adaptive_localized_energy vs matched adaptive_probability_length_rich\n\
    \   - adaptive_combined_rich, adaptive_kan_tsl_refit, adaptive_kan_cl (2605.12306), adaptive_scale_bias, plus frozen priors.\n\
    \   - Enforce strict causal block delay: block t predictions are sealed before block t labels are released; TEST300 labels\
    \ are never opened.\n3. Run strictly non-interfering diagnostic shadows (asserting 0.0 diff on confirmatory online predictions\
    \ with shadows enabled vs disabled):\n   - SLICE sequential conformal e-value test martingale shift detector (arXiv:2610.13855)\n\
    \   - Betting-Based e-CRC block feasibility shadow (arXiv:2606.29054)\n   - Configuration-Shift (2608.01460), PACE, Cost-Aware\
    \ ACI (2605.24463), UP-OCP, OLCP, and Counterfactual IPW-OCP shadows.\n4. Execute real E2E-020 hard-exit (exit code 73)\
    \ crash-and-resume test mid-stream proving exact 0.0 bit-for-bit prediction parity after recovery.\n5. Seal final online\
    \ TEST300 predictions (sealed_online_predictions.json) with SHA256 for Exp10028; keep verdict_class='null' (pre-audit\
    \ seal only, zero efficacy claim).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\n\
    conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating Exp10019/Exp10025/Exp9799/Exp10012\
    \ inputs.\n2. Add REQ-REPORT-10027-* / SCENARIO-REPORT-10027-* specs, then write truthfulqa_shifted_self_learning_10027.py,\
    \ experiment_10027_v845_truthfulqa_shifted_self_learning.py, and test_v845_truthfulqa_shifted_self_learning_10027.py in\
    \ chunks <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines after General->TruthfulQA\
    \ stream, Wikipedia->TruthfulQA stream, SLICE/e-CRC/PACE shadow non-interference check, E2E-020 exit-73 crash recovery,\
    \ each owned gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10027_v845_truthfulqa_shifted_self_learning.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10027), task_id\
    \ ('exp10027-truthfulqa-shifted-self-learning'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10027), reproducibility_checksum, verdict_class ('null'), honest_verdict, health_run, target_model, MODEL_SPECS\
    \ ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, truthfulqa_online_predictions_ready_score, stream_block_count\
    \ (10), released_item_count (300), test300_label_access_count (0), evaluator_vault_opened (false), shadow_noninterference_max_abs_diff\
    \ (0.0), e2e_020_exit73_recovery_max_abs_diff (0.0), slice_martingale_shadow_summary, ecrc_shadow_summary, pace_and_config_shift_shadow_summary,\
    \ sealed_online_predictions_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10027_v845_truthfulqa_shifted_self_learning.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10028-truthfulqa-decision-audit
  title: 'Exp10028: Authenticate Exp10026/Exp10027 seals, open Exp10020 TruthfulQA TEST300 labels once (N=300, 10,000 paired
    bootstrap draws, seed=10020), audit Open-Domain GAP-ORACLE-DISTINCT, Incremental Energy Fusion (combined_rich vs probability_length_rich),
    Betting e-CRC vs Empirical Bernstein vs Pure-CAL216 FST-CP phase diagram (arXiv:2606.29054), SLICE conformal e-values
    (arXiv:2610.13855), symmetric CGM, TOUCKAN, Adversarial vs Non-Adversarial & TRACT length tertiles, 13-source transfer,
    and shifted self-learning'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10028_v845_truthfulqa_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10025-truthfulqa-admission
    artifact_field: truthfulqa_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10026-truthfulqa-prospective-energy
    artifact_field: truthfulqa_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10027-truthfulqa-shifted-self-learning
    artifact_field: truthfulqa_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10002-wiki-decision-audit
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10002 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10014 gates on TAUTOLOGY-clean V844 admission (Exp10011), prospective seals (Exp10012), and shifted
      self-learning seals (Exp10013).
    retire_if_same_verdict: true
  - experiment_id: exp9975-acl-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9975-acl-decision-audit was pre-emptively skipped by the conductor (zero GPU/CPU waste) because
      upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10026 sealed all 24 prospective TruthfulQA item arms plus Pure-CAL216 FST-CP, Betting e-CRC (arXiv:2606.29054),\
    \ Empirical Bernstein, SLICE conformal e-values (arXiv:2610.13855), HG-CRC, DS-CP, CSA, CLIFT, and e-Closure. Exp10027\
    \ sealed all causal delayed-block shifted self-learning predictions (General vs Wikipedia -> TruthfulQA STREAM300). Exp10020's\
    \ TEST300 evaluator vault remains unopened until this one-shot confirmatory audit authenticates both upstream seals.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/wiki_decision_audit_10014.py (READ-ONLY passed V844 reference)\n\
    - scripts/experiments/experiment_10014_v844_wiki_decision_audit.py (READ-ONLY)\n- tests/python/test_v844_wiki_decision_audit_10014.py\
    \ (READ-ONLY)\n\nTASK:\nAuthenticate Exp10026 and Exp10027 seals BEFORE opening Exp10020's TEST300 evaluator vault once\
    \ (N=300, 10,000 shared paired bootstrap draws, seed=10020) and publish an honest, un-retuned decision audit.\n1. Create\
    \ ONLY new V845-owned files:\n   - openspec/capabilities/v845-truthfulqa-decision-audit-10028/spec.md\n   - python/carnot/reporting/truthfulqa_decision_audit_10028.py\n\
    \   - scripts/experiments/experiment_10028_v845_truthfulqa_decision_audit.py\n   - tests/python/test_v845_truthfulqa_decision_audit_10028.py\n\
    2. Record monotonic timestamps proving seals_authenticated_before_label_open=True and test300_label_open_count=1. Never\
    \ refit, recalibrate, or select thresholds on TEST300.\n3. Compute 10,000-draw paired bootstrap contrasts (seed=10020,\
    \ shared_bootstrap_draws_checksum) for:\n   - Primary standalone: localized_contrastive_energy vs probability_length_rich\
    \ (AUROC, Brier, accepted risk/coverage -> sets prospective_energy_increment_score and independent_generalization_score)\n\
    \   - Pre-registered secondary Incremental Energy Fusion: combined_rich vs probability_length_rich (AUROC, Brier, alpha=0.10\
    \ certified acceptance)\n   - Symmetric CGM: cgm_semantic_energy vs cgm_prob_control\n   - Nonlinear KAN/energy: touckan_energy\
    \ vs kan_tsl_energy & localized_contrastive_energy; localized_contrastive_energy vs legacy_raw_energy\n   - 13-source\
    \ zero-shot transfer: general_localized_transfer vs wiki_localized_transfer and all 14 zero-shot heads\n   - Shifted self-learning:\
    \ adaptive_localized_energy vs adaptive_probability_length_rich from BOTH General and Wikipedia warm-starts (sets shifted_learning_signal_score).\n\
    4. Audit the Certification Phase Diagram (arXiv:2606.29054) and SLICE conformal e-values (arXiv:2610.13855) on TEST300\
    \ across alpha in {0.10, 0.20, 0.40}: compare Pure-CAL216 FST-CP, Betting e-CRC, Empirical Bernstein, Hoeffding, and e-Closure\
    \ on accepted count, empirical accepted error, and certification validity (report ecrc_certified_alpha01_score alongside\
    \ pure_cal_primary_fst_certified_alpha01_score).\n5. Audit Adversarial vs Non-Adversarial strata and TRACT-style answer-length\
    \ tertile invariance (exact answer-token-matched pairs + tertile contrasts).\n6. Declare verdict_class='positive' ONLY\
    \ if the pre-registered primary prospective_energy_increment_score == 1; otherwise declare verdict_class='null' honestly\
    \ even if secondary combined_rich, CGM, or e-CRC contrasts win!\n\nVALIDATION GATE POLICY (operator decision 2026-11-30).\
    \ This policy overrides any\nconflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates\
    \ and verdicts, including contract_ready_score and every other *_ready_score,\n   depend only on checks of the code that\
    \ this milestone creates or changes. Those checks\n   include every existing test that imports a changed module. If there\
    \ is nothing to\n   check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards,\
    \ historical shards, repository-wide\n   suites) are a repository health run. Run it after the gating checks, with a time\n\
    \   limit. The artifact field health_run is required: record what ran, and every failure\n   and timeout. A health run\
    \ result never changes a gate, a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration)\
    \ is a reported\n   measurement. It is never part of pass or fail, and new tests do not assert it.\n   Exception: the\
    \ external Victris 1000 ms reply budget remains a gate. Process\n   safety timeouts and artifact fabrication checks (such\
    \ as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in every artifact that reports a\n   readiness\
    \ score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files\
    \ and authenticating Exp10025/Exp10026/Exp10027 seals.\n2. Add REQ-REPORT-10028-* / SCENARIO-REPORT-10028-* specs, then\
    \ write truthfulqa_decision_audit_10028.py, experiment_10028_v845_truthfulqa_decision_audit.py, and test_v845_truthfulqa_decision_audit_10028.py\
    \ in chunks <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines after seal authentication,\
    \ single TEST300 open, 10k bootstrap contrasts, e-CRC/SLICE/FST-CP certification audit, Adversarial/TRACT stratification,\
    \ each owned gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10028_v845_truthfulqa_decision_audit.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10028), task_id\
    \ ('exp10028-truthfulqa-decision-audit'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10020), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, truthfulqa_audit_complete_score, prospective_energy_increment_score, independent_generalization_score,\
    \ shifted_learning_signal_score, pure_cal_primary_fst_certified_alpha01_score, ecrc_certified_alpha01_score, seals_authenticated_before_label_open\
    \ (true), test300_label_open_count (1), test_sample_size (300), bootstrap_draws (10000), shared_bootstrap_draws_checksum,\
    \ static_arm_metrics, paired_bootstrap_contrasts, combined_rich_fusion_contrast, cgm_secondary_contrast, ecrc_vs_fst_cp_phase_diagram_test300,\
    \ slice_conformal_evalues_test300, adversarial_vs_nonadversarial_summary, length_tertile_invariance_summary, transfer_thirteen_source_summary,\
    \ online_arm_metrics, online_bootstrap_contrasts, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10028_v845_truthfulqa_decision_audit.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10029-truthfulqa-complete-cost-and-pad-shift
  title: 'Exp10029: Benchmark native flash_attn=True L_pad=512 complete-service cost across 3 fresh GPU1 processes (first
    100 TruthfulQA TEST300 items, 600 forwards, 0.0 drift, 100% parity, shared-prep A/B 0.0 diff) AND execute Carnot''s FIRST
    causal same-cohort Inference-Time Configuration-Shift audit (arXiv:2610.28937 / 2608.01460) running the exact same 100
    items under retained Exp9981 L_pad=1024 (200 forwards, zero domain/cohort/CAL confounding, label_access_count=0), plus
    updated 2026 external HW/Rust map (incl. 2611.25352)'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 22
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10019-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10019-contract
    artifact_field: v842_pad1024_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp10026-truthfulqa-prospective-energy
    artifact_field: truthfulqa_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp10027-truthfulqa-shifted-self-learning
    artifact_field: truthfulqa_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10003-wiki-complete-cost
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10003 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10015 gates on retained Exp9981 L_pad=1024 runtime and V844 Exp10012/Exp10013 seals, and explicitly
      unit-tests random_seed=10015, direct-import strict mypy, and zero TAUTOLOGY flags.
    retire_if_same_verdict: true
  - experiment_id: exp9990-acl-complete-cost
    verdict: complete_disqualified_v842_acl_complete_cost
    addressed_by: In V842, Exp9990 (results/experiment_9990_v842_acl_complete_cost.json, sha256:ac6e669653b492c45a1380228d2ca358c5b5f3f62c6c234fca1abc2bd0454274)
      passed all 10 technical gates (ast_importers, owned_pytest, coverage_combine, ruff, format, mypy, spec, 100.0 percent
      owned statement coverage, cold_replay, row_lint), 100 percent native parity, 0.0 drift, 3.246x frozen-LLM Amdahl ceiling,
      and 0.765s shared-prep savings. It disqualified solely on verifier_check (METHODOLOGY_MISSING severity=warn) because
      the candidate artifact omitted top-level integer random_seed. Exp10003 emits explicit top-level random_seed=10003 and
      reproducibility_checksum ('sha256:...'), explicitly asserts both fields in owned unit tests, keeps direct-import strict
      mypy and unified verifier_check, and benchmarks native L_pad=1024 complete-service cost on lettucedetect-wikipedia.
    retire_if_same_verdict: true
  - experiment_id: exp9976-acl-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9976-acl-complete-cost was pre-emptively skipped by the conductor (zero GPU/CPU waste) because
      upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9961-mmlupro-complete-cost
    verdict: complete_disqualified_v840_mmlupro_complete_cost
    addressed_by: In V840, Exp9961 (sha256:dd6e44a85cc0cbf7452617448e0b8b5de9d7e2d78a3d427b3f200b35b4d5db94) passed 100 percent
      of its GPU1 complete-service checks (600 live forwards, 0.0 cross-process drift, 5.55e-16 native parity, 100 percent
      decision parity, prep_reuse_max_abs_diff=0.0 saving 0.231s, 100.0 percent coverage across 301/301 statements, ruff,
      format, spec_coverage, cold_replay, verifier_check, and row_lint) and disqualified solely on mypy --strict because mmlupro_complete_cost_9961.py:285
      accessed implicitly re-exported dialogue_complete_cost_9815.code_importers. Exp9976 imports code_importers directly
      from its defining module, qualifies native L_pad=1024 complete-service cost on lettucedetect-acl under Exp9967's runtime,
      and passes mypy --strict cleanly before artifact publication.
    retire_if_same_verdict: true
  - experiment_id: exp9936-nlifever-complete-cost
    verdict: complete_disqualified_v838_nlifever_complete_cost
    addressed_by: In V838, Exp9936 (results/experiment_9936_v838_nlifever_complete_cost.json, sha256:500eb13b72221dc4267dd9f990071a0668f1211f5ff2f836d5bb1eede7bbc819)
      passed 10 of 11 gates (0.0 cross-process drift, 1.0 native parity, 0.0 shared-prep A/B diff saving 0.1726s, 9.06x frozen-LLM
      Amdahl ceiling, live GPU1 telemetry 100 percent util / 16746 MB peak VRAM) and disqualified solely on verifier_check
      because scripts/adversarial_verify.py:709 emits max_severity == -1 when flag_count == 0 and flagged_count == 0, while
      Exp9936 asserted max_severity == 0. Exp9949 fixes the verifier_check predicate mechanically to exit_code == 0 and flagged_count
      == 0 and all(r.get('max_severity', 99) <= 0 for r in reports), satisfying Exp9938's native_cost_shared_prep continuation
      condition on MMLU-Pro.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10015 closed Carnot's first qualified native L_pad=1024 complete-service cost (0.0 drift, 100% parity,\
    \ 5.78x Amdahl ceiling, peak GPU1 VRAM 17,200 MB). Meanwhile, Exp10017 proved causal_padding_effect_identified=False because\
    \ no matched same-cohort L_pad=512 vs L_pad=1024 experiment existed, and Doula et al. (NeurIPS 2026, arXiv:2610.28937)\
    \ + Zhu et al. (arXiv:2608.01460) show inference-time configuration shifts must be audited on matched cohorts.\nBecause\
    \ all 816 TruthfulQA items have max_tok <= 71, the EXACT SAME 100 TruthfulQA TEST300 items run under BOTH retained Exp9774\
    \ L_pad=512 AND retained Exp9981 L_pad=1024 with the exact same frozen Qwen3.8-27B GGUF, tokenizer, prompts, and fitted\
    \ heads — isolating pure padding shift with zero domain, cohort, or CAL-size confounding!\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/wiki_complete_cost_10015.py (READ-ONLY passed V844 reference)\n- scripts/experiments/experiment_10015_v844_wiki_complete_cost.py\
    \ (READ-ONLY)\n- tests/python/test_v844_wiki_complete_cost_10015.py (READ-ONLY)\n\nTASK:\nExecute both qualified native\
    \ L_pad=512 complete-service cost AND Carnot's first causal same-cohort L_pad=512 vs L_pad=1024 Configuration-Shift audit\
    \ on the first 100 TruthfulQA TEST300 items (evaluator_vault_opened=False, label_access_count=0, generated_tokens=0).\n\
    1. Create ONLY new V845-owned files:\n   - openspec/capabilities/v845-truthfulqa-complete-cost-and-pad-shift-10029/spec.md\n\
    \   - python/carnot/reporting/truthfulqa_complete_cost_and_pad_shift_10029.py\n   - scripts/experiments/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.py\n\
    \   - tests/python/test_v845_truthfulqa_complete_cost_and_pad_shift_10029.py\n2. Lane A — Native L_pad=512 Complete-Service\
    \ Cost (3 fresh GPU1 subprocesses, 200 forwards each = 600 live forwards):\n   - Verify 0.0 cross-process drift, 100%\
    \ native decision parity against Exp10026 sealed predictions, shared-prep A/B 0.0 tensor diff, cold model load timings,\
    \ frozen-LLM Amdahl ceilings, and adaptation/guard overhead (KAN-CL + SLICE + e-CRC + PACE on released TRAIN300).\n3.\
    \ Lane B — First Causal Same-Cohort Configuration-Shift Audit (arXiv:2610.28937 + 2608.01460):\n   - Run 1 fresh GPU1\
    \ subprocess under retained Exp9981 L_pad=1024 on the EXACT SAME 100 items (200 live forwards; total 800 live forwards\
    \ across Lanes A+B).\n   - Holding model, weights, tokenizer, prompts, and Exp10026 fitted heads fixed while changing\
    \ ONLY L_pad: 512 -> 1024, measure per-item max_abs_logit_diff, energy_diff, probability_diff, Pure-CAL216 FST-CP / Betting\
    \ e-CRC decision flip counts and flip rates (accept/abstain/reject), and accepted coverage shift (label_access_count=0;\
    \ Exp10031 joins read-only with Exp10028 audit outcomes if needed).\n4. Record task-linked gpu_telemetry (concurrent_model_count=1,\
    \ gpu_monitor_available, runner_selection='single_gpu_leased_gpu1') and structured dict phase_timings_s.\n5. Update external_hardware_rust_map\
    \ with 2026 external leads: Neuromorphic Constraint Compilation (arXiv:2611.25352), CN101 (2608.00754), Anechoic Onsager\
    \ FPGA Ising (2610.13368), FPGA-ASIC Ising Co-Design (2602.15985), KANELÉ (Duchstf/KANELE), philtomson/KAN_LUT, srigas/jaxKAN,\
    \ Burn/kan-rust, Extropic Z1/Z1T/THRML/Torx/Thermalizers, and Logical Intelligence Kona 1.0/Aleph — with explicit local_speedup_claim=False.\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n   include\
    \ every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run, the gate\
    \ fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are a repository\
    \ health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required: record\
    \ what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of pass or fail,\
    \ and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate. Process\n \
    \  safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1\
    \ in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and\
    \ after reading EXISTING CODE TO READ FIRST files and authenticating Exp10019/Exp10026/Exp10027 inputs.\n2. Add REQ-REPORT-10029-*\
    \ / SCENARIO-REPORT-10029-* specs, then write truthfulqa_complete_cost_and_pad_shift_10029.py, experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.py,\
    \ and test_v845_truthfulqa_complete_cost_and_pad_shift_10029.py in chunks <=200 lines with flushed progress lines between\
    \ calls.\n3. Print flushed progress lines before and after each of the 3 L_pad=512 GPU1 processes, the 1 L_pad=1024 causal\
    \ shift GPU1 process, every 25 items inside GPU loops (heartbeat <=60s), shared-prep A/B, adaptation overhead, each owned\
    \ gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10029), task_id\
    \ ('exp10029-truthfulqa-complete-cost-and-pad-shift'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10029), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS\
    \ (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle\
    \ (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, service_cost_ready_score,\
    \ adaptation_cost_ready_score, cost_inventory_ready_score, causal_pad_shift_ready_score, benchmark_item_count (100), total_live_forwards\
    \ (800), evaluator_vault_opened (false), label_access_count (0), cross_process_max_abs_drift, max_cross_process_prob_diff,\
    \ all_prep_tensors_equal, cold_model_load_timings_s, complete_service_latency_summary, amdahl_ceiling_summary, adaptation_guard_overhead,\
    \ causal_same_cohort_pad_shift_summary, concurrent_model_count (1), gpu_monitor_available, runner_selection ('single_gpu_leased_gpu1'),\
    \ gpu_telemetry, external_hardware_rust_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun:\
    \ cd {project_root} && CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10029_v845_truthfulqa_complete_cost_and_pad_shift.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10030-truthfulqa-rust-parity
  title: 'Exp10030: Implement TAUTOLOGY-clean zero-unsafe pure-Rust TruthfulQA 24-head item scorer (10 in-domain incl. CGM
    energy & TOUCKAN [2610.29909] + 14 unchanged zero-shot heads from all 13 retained authorities) plus Betting-Based e-CRC
    & Empirical Bernstein (arXiv:2606.29054), SLICE Conformal E-Values (arXiv:2610.13855), and Pure-CAL216 FST-CP/HG-CRC/DS-CP/CSA/CLIFT/e-Closure
    parity in crates/carnot-core/src/bin/contrastive_energy_10030.rs proving <=1e-12 float64 parity across all 816 items'
  phase: 4
  track: rust
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10030_v845_truthfulqa_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp10025-truthfulqa-admission
    artifact_field: truthfulqa_admission_ready_score
    op: ==
    value: 1
  - upstream: exp10026-truthfulqa-prospective-energy
    artifact_field: truthfulqa_static_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp10004-wiki-rust-parity
    verdict: blocked_gate_check_failed
    addressed_by: In V843, Exp10004 pre-gate blocked cleanly because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end
      TAUTOLOGY flags. Exp10016 gates on TAUTOLOGY-clean V844 Exp10011 and Exp10012.
    retire_if_same_verdict: true
  - experiment_id: exp9977-acl-rust-parity
    verdict: blocked_upstream_retired
    addressed_by: In V841, exp9977-acl-rust-parity was pre-emptively skipped by the conductor (zero GPU/CPU waste) because
      upstream exp9966-acl-cohort-authority blocked exp9967-pad1024-runtime-determinism solely on its brittle len(official)
      != 78 check (actual measured eligible official test rows = 79). V842 Exp9980 fixes the check via the Range-Checked All-Eligible-Official-Holdout
      Rule, unblocking Exp9981 and the entire ACL pipeline cleanly.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nIn V844, Exp10016 (results/experiment_10016_v844_wiki_rust_parity.json, sha256:858f5f4e599bdacba11f77db9b7e9e83dc4646b045e04e130aba4dae6efe3b07)\
    \ proved zero-unsafe pure-Rust parity across 23 item heads (6.66e-16) and 3 token heads (2.22e-16) with 100% decision\
    \ agreement and 0 unsafe blocks.\nExp10030 extends Carnot's production Rust verification path (FR-05/FR-08/NFR-01/NFR-02)\
    \ to all 24 TruthfulQA item heads plus Betting-Based e-CRC (arXiv:2606.29054), Empirical Bernstein, SLICE conformal e-values\
    \ (arXiv:2610.13855), and Pure-CAL216 FST-CP/HG-CRC/DS-CP/CSA/CLIFT/e-Closure across all 816 admitted TruthfulQA items\
    \ (label_access_count=0).\n\nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_10016.rs (READ-ONLY\
    \ passed V844 Rust reference)\n- python/carnot/reporting/wiki_rust_parity_10016.py (READ-ONLY passed V844 reference)\n\
    - scripts/experiments/experiment_10016_v844_wiki_rust_parity.py (READ-ONLY)\n- tests/python/test_v844_wiki_rust_parity_10016.py\
    \ (READ-ONLY)\n\nTASK:\nImplement TAUTOLOGY-clean zero-unsafe pure-Rust parity across all 816 admitted TruthfulQA items,\
    \ all 24 item heads, and all Pure-CAL216 + Betting e-CRC + SLICE conformal lanes.\n1. Create ONLY new V845-owned files:\n\
    \   - openspec/capabilities/v845-truthfulqa-rust-parity-10030/spec.md\n   - crates/carnot-core/src/bin/contrastive_energy_10030.rs\n\
    \   - python/carnot/reporting/truthfulqa_rust_parity_10030.py\n   - scripts/experiments/experiment_10030_v845_truthfulqa_rust_parity.py\n\
    \   - tests/python/test_v845_truthfulqa_rust_parity_10030.py\n2. Ensure zero unsafe blocks (unsafe_block_count == 0 verified\
    \ via AST/regex scan), clean `cargo fmt --check`, `cargo clippy -p carnot-core --bin contrastive_energy_10030 -- -D warnings`,\
    \ `cargo test -p carnot-core --bin contrastive_energy_10030`, and `cargo build --release -p carnot-core --bin contrastive_energy_10030`.\n\
    3. Prove max_abs_prob_diff_all_heads <= 1e-12, max_abs_ecrc_bound_diff <= 1e-12, max_abs_slice_evalue_diff <= 1e-12, and\
    \ decision_agreement_rate == 1.0 across all 816 items and all 24 heads with label_access_count=0.\n4. Keep subset-max\
    \ parity numbers strictly nested inside parity_breakdown (never emit duplicate top-level ULP floats that could trigger\
    \ CRITICAL: TAUTOLOGY). Measure descriptive_batch_speedup_x as a reported measurement only (never assert speedup in tests).\n\
    \nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting instruction in this task,\
    \ in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and every other\
    \ *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n   include\
    \ every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run, the gate\
    \ fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are a repository\
    \ health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required: record\
    \ what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of pass or fail,\
    \ and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate. Process\n \
    \  safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1\
    \ in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed progress line before and\
    \ after reading EXISTING CODE TO READ FIRST files and authenticating Exp10025/Exp10026 inputs.\n2. Add REQ-RUST-10030-*\
    \ / SCENARIO-RUST-10030-* specs, then write contrastive_energy_10030.rs, truthfulqa_rust_parity_10030.py, experiment_10030_v845_truthfulqa_rust_parity.py,\
    \ and test_v845_truthfulqa_rust_parity_10030.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print\
    \ flushed progress lines before and after cargo fmt/clippy/test/build --release, 816-item x 24-head parity execution,\
    \ each owned Python gate check, cold replay, and post-gate health_run.\n4. Publish results/experiment_10030_v845_truthfulqa_rust_parity.json\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, benchmark, subprocess, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any other pre-existing shared Python module. Import any read-only helper directly from its defining module (mypy\
    \ --strict direct-import hygiene).\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified\
    \ verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1,\
    \ all flags severity==\"info\"), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing\
    \ the canonical deliverable JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to\
    \ a pre-run agent file) and emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across\
    \ launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on\
    \ GPU tasks), task_timestamps (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per\
    \ V844 operational retro).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check,\
    \ ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10030), task_id\
    \ ('exp10030-truthfulqa-rust-parity'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'), random_seed\
    \ (10030), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class\
    \ ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps,\
    \ task_clock_reference, truthfulqa_rust_parity_ready_score, head_count (24), item_count (816), unsafe_block_count (0),\
    \ max_abs_prob_diff_all_heads, max_abs_ecrc_bound_diff, max_abs_slice_evalue_diff, decision_agreement_rate, python_batch_ms,\
    \ rust_batch_ms, descriptive_batch_speedup_x, label_access_count (0), parity_breakdown, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10030_v845_truthfulqa_rust_parity.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10031-fourteen-benchmark-regime-synthesis
  title: 'Exp10031: Execute SHA256-authenticated, read-only 14-benchmark cross-domain, cross-length & incremental energy-fusion
    regime synthesis (V828-V845, N=4,100 sealed TEST items, label_access_count=0): move open-domain ungrounded from singleton
    k=1 to k=2, add first 14-benchmark DerSimonian-Laird meta-analysis of combined_rich vs probability_length_rich (incremental
    energy fusion), integrate Exp10029 causal same-cohort L_pad=512->1024 padding-shift audit (arXiv:2610.28937 / 2608.01460),
    synthesize Betting e-CRC (2606.29054) vs FST-CP, CGM k=3, leave-one-out sensitivity, and 14x14 transfer matrix'
  phase: 4
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10031_v845_fourteen_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp10019-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp10028-truthfulqa-decision-audit
    artifact_field: truthfulqa_audit_complete_score
    op: ==
    value: 1
  - upstream: exp10029-truthfulqa-complete-cost-and-pad-shift
    artifact_field: causal_pad_shift_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp5708-sota-exact-constraint-canary
    verdict: 'blocked: parse_failures'
    addressed_by: Title-token overlap only. Exp5708 was a live-generation constraint canary; Exp10017 is a pure-CPU, read-only,
      SHA256-authenticated meta-synthesis over 13 published sealed V828-V844 decision audit JSONs (N=3,800) with no_model_load,
      zero parsing of free-form LLM generations, and current_milestone_only_v1 gating.
    retire_if_same_verdict: true
  - experiment_id: exp5711-arc-relational-goal-energy-live-qualification
    verdict: 'complete: relational_goal_energy_live_route_qualified_no_solve_claim'
    addressed_by: Title-token overlap only. Exp5711 qualified an ARC live route; Exp10017 executes a non-ARC DerSimonian-Laird
      random-effects meta-analysis, Mycelium provenance/typology stratification, and L_pad=512 vs L_pad=1024 configuration-shift
      (2608.01460) synthesis over 13 sealed V828-V844 benchmarks (N=3,800 TEST items) with zero re-fitting and zero label
      access.
    retire_if_same_verdict: true
  prompt: "CONTEXT:\nExp10017 (results/experiment_10017_v844_thirteen_benchmark_regime_synthesis.json, sha256:bf829ede06379c3f89384aa937ef7ef0251904bfbdb53c38b0ce4d8f84a067ea,\
    \ k=13, N=3,800) synthesized all 13 prior sealed TEST audits and isolated three exact scientific gaps: (1) open-domain\
    \ ungrounded was a singleton (k=1: HaluEval/general); (2) causal_padding_effect_identified=False with no matched same-cohort\
    \ L_pad=512 vs L_pad=1024 experiment; and (3) combined_rich vs probability_length_rich (which won +2.23pp AUROC / +0.0242\
    \ Brier on Exp10014 Wikipedia) had never been meta-analyzed across all sealed benchmarks.\nExp10031 upgrades Exp10017\
    \ to a SHA256-authenticated, read-only 14-benchmark synthesis spanning ALL 14 sealed TEST audits from V828 through V845\
    \ (N=4,100 sealed TEST items, zero re-fitting, label_access_count=0):\n- L_pad=512 (k=12, N=3,500): Exp9801 (HaluEval/general),\
    \ Exp9814 (HaluEval/dialogue), Exp9827 (HaluEval/qa), Exp9840 (FEVER Gold), Exp9870 (PRMBench_Preview), Exp9883 (GSM-Plus),\
    \ Exp9896 (HaluEval/summarization), Exp9909 (lettucedetect-readme), Exp9922 (tool-output), Exp9935 (nli_fever), Exp9960\
    \ (MMLU-Pro), Exp10028 (TruthfulQA).\n- L_pad=1024 (k=2, N=600): Exp9989 (lettucedetect-acl), Exp10014 (lettucedetect-wikipedia).\n\
    - Causal same-cohort padding shift: Exp10029 (exact same 100 TruthfulQA TEST300 items under L_pad=512 and L_pad=1024).\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/thirteen_benchmark_regime_synthesis_10017.py (READ-ONLY passed\
    \ V844 reference)\n- scripts/experiments/experiment_10017_v844_thirteen_benchmark_regime_synthesis.py (READ-ONLY)\n- tests/python/test_v844_thirteen_benchmark_regime_synthesis_10017.py\
    \ (READ-ONLY)\n\nTASK:\nExecute the read-only, SHA256-authenticated 14-benchmark cross-domain, cross-length, and incremental\
    \ energy-fusion synthesis (N=4,100 sealed TEST items, label_access_count=0).\n1. Create ONLY new V845-owned files:\n \
    \  - openspec/capabilities/v845-fourteen-benchmark-regime-synthesis-10031/spec.md\n   - python/carnot/reporting/fourteen_benchmark_regime_synthesis_10031.py\n\
    \   - scripts/experiments/experiment_10031_v845_fourteen_benchmark_regime_synthesis.py\n   - tests/python/test_v845_fourteen_benchmark_regime_synthesis_10031.py\n\
    2. Authenticate all 14 sealed audit JSONs plus Exp10029 by SHA256 before reading; assert aggregation_only=True and label_access_count=0.\n\
    3. Compute DerSimonian-Laird random-effects meta-analyses (point, CI95, Q, I^2, tau^2) for:\n   - Primary standalone localized_contrastive_energy\
    \ vs probability_length_rich across k=14 (N=4,100) and stratified by Mycelium regime (now open-domain ungrounded k=2:\
    \ HaluEval/general + TruthfulQA!)\n   - NEW: Incremental Energy Fusion combined_rich vs probability_length_rich across\
    \ all available sealed benchmarks (explicitly tracking missing cells rather than coercing to 0!)\n   - Symmetric CGM (cgm_semantic_energy\
    \ vs cgm_prob_control) across k=3 (ACL, Wikipedia, TruthfulQA)\n   - Token/span localization across k=3 span corpora (README,\
    \ ACL, Wikipedia) preserving the -18.16pp span_auroc negative finding honestly.\n4. Integrate Exp10029's causal same-cohort\
    \ L_pad=512 -> L_pad=1024 Configuration-Shift evidence (arXiv:2610.28937 + 2608.01460) explicitly separated from observational\
    \ cross-benchmark L_pad=512 (k=12) vs L_pad=1024 (k=2) comparisons.\n5. Synthesize Betting e-CRC (arXiv:2606.29054) vs\
    \ Pure-CAL FST-CP alpha=0.10 certification, TRACT length-invariance meta-check, leave-one-benchmark-out sensitivity, online\
    \ shifted-learning regime summary, and the 14x14 transfer matrix with explicit scientific_limitations and dependent-cohort\
    \ caveats.\n6. Set verdict_class='positive' ONLY if the primary 14-benchmark standalone pooled AUROC CI95 lower bound\
    \ is strictly > 0; otherwise report verdict_class='null' honestly (keeping incremental energy-fusion and CGM findings\
    \ clearly labeled as secondary/exploratory).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any\nconflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score,\n   depend only on checks of the code that this milestone creates\
    \ or changes. Those checks\n   include every existing test that imports a changed module. If there is nothing to\n   check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n\
    \   suites) are a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run\
    \ is required: record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict,\
    \ or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is\
    \ never part of pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put\
    \ gate_policy = current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1.\
    \ Print a flushed progress line before and after reading EXISTING CODE TO READ FIRST files and authenticating all 14 sealed\
    \ audits plus Exp10029.\n2. Add REQ-REPORT-10031-* / SCENARIO-REPORT-10031-* specs, then write fourteen_benchmark_regime_synthesis_10031.py,\
    \ experiment_10031_v845_fourteen_benchmark_regime_synthesis.py, and test_v845_fourteen_benchmark_regime_synthesis_10031.py\
    \ in chunks <=200 lines with flushed progress lines between calls.\n3. Print flushed progress lines after DerSimonian-Laird\
    \ standalone + incremental-fusion meta-analyses, Mycelium stratification, causal same-cohort pad-shift integration, e-CRC/FST-CP\
    \ synthesis, leave-one-out sensitivity, 14x14 transfer matrix, each owned gate check, cold replay, and post-gate health_run.\n\
    4. Publish results/experiment_10031_v845_fourteen_benchmark_regime_synthesis.json and print a final flushed summary.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing\
    \ shared Python module. Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).\n\
    - Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\", exact task_id, exact integer\
    \ experiment_id, integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean\
    \ (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity==\"info\"\
    ), and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ emit structured top-level dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute,\
    \ owned_gates, cold_replay, artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps\
    \ (started_at_utc, ended_at_utc, wall_time_s), task_clock_reference, and runner_identity (per V844 operational retro).\n\
    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format\
    \ --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json under the unified predicate (warning_count==0 and critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10031), task_id\
    \ ('exp10031-fourteen-benchmark-regime-synthesis'), milestone ('2026.12.845'), gate_policy ('current_milestone_only_v1'),\
    \ random_seed (10031), reproducibility_checksum, verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS\
    \ ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, fourteen_benchmark_synthesis_ready_score, aggregation_only (true),\
    \ benchmark_count (14), total_sealed_test_items (4100), label_access_count (0), authenticated_audit_references, pooled_random_effects_summary,\
    \ combined_rich_fusion_meta_summary, mycelium_regime_stratification, length_regime_and_causal_pad_shift_summary, secondary_pooled_summary,\
    \ conformal_and_ecrc_certification_summary, leave_one_benchmark_out_summary, length_invariance_meta_check, transfer_matrix_summary,\
    \ online_learning_regime_summary, scientific_limitations, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_10031_v845_fourteen_benchmark_regime_synthesis.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp10032-capstone
  title: 'Exp10032: Unconditionally reconcile all 14 V845 outcomes (Exp10019-Exp10032), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V844 lineage read-only (56 milestones), integrate TruthfulQA TEST300 audit + Betting e-CRC (2606.29054)
    + SLICE (2610.13855), first causal same-cohort L_pad=512->1024 Configuration-Shift audit (2610.28937), zero-unsafe 24-head
    pure-Rust parity, 14-benchmark cross-domain & energy-fusion synthesis (N=4,100), and Victris v46, assert milestone==2026.12.845,
    task_id & integer random_seed on every row, and freeze honest continuation boundaries for V846'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.845
  deliverable: results/experiment_10032_v845_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp10005-capstone
    verdict: blocked_v843_upstream_reconciliation
    addressed_by: In V843, Exp10005 passed reconciliation_ready_score=1 (G1-G4 all true, identity_issues=[]) and honestly
      declared verdict_class='blocked' solely because Exp9996-Exp9998 disqualified on top-level slice_start/slice_end TAUTOLOGY
      flags, blocking Exp9999-Exp10004. Exp10018 unconditionally reconciles all 13 V844 outcomes (Exp10006-Exp10018) with
      the Step-6 nested-shard_spec fix in place, declaring verdict_class='blocked' (never 'partial') if any upstream task
      is missing/blocked/disqualified.
    retire_if_same_verdict: true
  - experiment_id: exp9978-capstone
    verdict: blocked_v841_upstream_reconciliation
    addressed_by: In V841, Exp9978 (results/experiment_9978_v841_capstone.json, sha256:b5b52871af5f57c4a90e440498856a79490c5e3d30760373402a1b7b996d38d9)
      passed reconciliation_ready_score=1, G1-G4 all true, and identity_issues=[], reporting honest_verdict=blocked_v841_upstream_reconciliation
      (verdict_class=blocked) because Exp9966's brittle len(official) != 78 check cascade-blocked Exp9967 and Exp9969-Exp9977.
      Exp9980 fixes Exp9966 cleanly via the Range-Checked All-Eligible-Official-Holdout Rule, and Exp9992 adds fine-grained
      subphase timing spans separating compute, owned_gates, cold_replay, artifact_gates, and health_run per results/operational_retro_2026_12_841.json.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nExp10032 is the unconditional capstone reconciliation for milestone 2026.12.845 (Exp10019-Exp10032).\
    \ It has no upstream structured gate so every V845 outcome is reconciled honestly whether upstream tasks pass, report\
    \ null, block, or disqualify. Remember CLAUDE.md verdict_class rule: if any upstream task is externally blocked, missing,\
    \ or disqualified, declare verdict_class='blocked' (NEVER 'partial', which triggers wasted retries).\n\nEXISTING CODE\
    \ TO READ FIRST:\n- python/carnot/reporting/v844_capstone.py (READ-ONLY passed V844 reference)\n- scripts/experiments/experiment_10018_v844_capstone.py\
    \ (READ-ONLY)\n- tests/python/test_v844_capstone_10018.py (READ-ONLY)\n- openspec/change-proposals/v844-capstone-inputs.json\
    \ (READ-ONLY)\n\nTASK:\nUnconditionally reconcile all 14 V845 outcomes (Exp10019-Exp10032), recompute stable G1-G4 via\
    \ scripts/publication_gate.py --json, preserve V789-V844 lineage read-only (historical_lineage_count=56), keep primary\
    \ JSON strictly <10 MB via compact hashed sidecars, and freeze honest continuation boundaries for V846.\n1. Create ONLY\
    \ new V845-owned files:\n   - openspec/capabilities/v845-capstone-10032/spec.md\n   - openspec/change-proposals/v845-capstone-inputs.json\n\
    \   - python/carnot/reporting/v845_capstone.py\n   - scripts/experiments/experiment_10032_v845_capstone.py\n   - tests/python/test_v845_capstone_10032.py\n\
    2. Authenticate all 13 upstream V845 artifacts (Exp10019-Exp10031) by SHA256 and assert exact milestone == \"2026.12.845\"\
    , exact task_id, exact integer experiment_id, integer random_seed, and gate_policy == \"current_milestone_only_v1\" on\
    \ every row (recording any mismatch in identity_issues and authentication_issues).\n3. Recompute stable G1-G4 via scripts/publication_gate.py\
    \ --json (never redefine the gate or revive deprecated publication_blocker_count).\n4. Integrate structured summaries\
    \ for: truthfulqa_cohort_and_shards_summary, truthfulqa_science_summary, causal_pad_shift_and_cost_summary, truthfulqa_rust_parity_summary,\
    \ fourteen_benchmark_synthesis_summary, shifted_learning_summary, and victris_summary without overclaiming any null or\
    \ blocked outcome.\n5. Freeze explicit continuation_decisions targeting milestone 2026.12.846 (never retrying an honest\
    \ null as a win).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\nconflicting instruction\
    \ in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score and\
    \ every other *_ready_score,\n   depend only on checks of the code that this milestone creates or changes. Those checks\n\
    \   include every existing test that imports a changed module. If there is nothing to\n   check, or a check did not run,\
    \ the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\n   suites) are\
    \ a repository health run. Run it after the gating checks, with a time\n   limit. The artifact field health_run is required:\
    \ record what ran, and every failure\n   and timeout. A health run result never changes a gate, a verdict, or a score.\n\
    3. Wall-clock timing (tick latency, test duration, shard duration) is a reported\n   measurement. It is never part of\
    \ pass or fail, and new tests do not assert it.\n   Exception: the external Victris 1000 ms reply budget remains a gate.\
    \ Process\n   safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy =\
    \ current_milestone_only_v1 in every artifact that reports a\n   readiness score.\n\nCONCRETE STEPS:\n1. Print a flushed\
    \ progress line before and after reading EXISTING CODE TO READ FIRST files and inspecting all 13 upstream V845 artifacts.\n\
    2. Add REQ-REPORT-10032-* / SCENARIO-REPORT-10032-* specs, then write v845-capstone-inputs.json, v845_capstone.py, experiment_10032_v845_capstone.py,\
    \ and test_v845_capstone_10032.py in chunks <=200 lines with flushed progress lines between calls.\n3. Print flushed progress\
    \ lines after publication_gate.py --json, 14-outcome reconciliation, each owned gate check, cold replay, and post-gate\
    \ health_run.\n4. Publish results/experiment_10032_v845_capstone.json and print a final flushed summary.\n- Emit a flushed\
    \ progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call (model load,\
    \ inference, benchmark, subprocess, test suite), and inside long loops (at least once every 60s) so no silence gap ever\
    \ approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between\
    \ tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s\
    \ hard cap.\n- Do NOT modify python/carnot/reporting/historical_contract_inputs.py or any other pre-existing shared Python\
    \ module. Import any read-only helper directly from its defining module (mypy --strict direct-import hygiene).\n- Include\
    \ owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.845\", exact task_id, exact integer experiment_id,\
    \ integer random_seed, and sha256 reproducibility_checksum; and (b) unified verifier_check passes on clean (max_severity=-1,\
    \ exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, all flags severity==\"info\"), and fails closed\
    \ on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable JSON.\n- Initialize\
    \ the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and emit structured top-level\
    \ dict phase_timings_s (disjoint append-only monotonic seconds across launch, input_load, compute, owned_gates, cold_replay,\
    \ artifact_gates, health_run, publication, plus GPU subphases on GPU tasks), task_timestamps (started_at_utc, ended_at_utc,\
    \ wall_time_s), task_clock_reference, and runner_identity (per V844 operational retro).\n- Run owned pytest with 100.0\
    \ percent statement coverage (zero exclusions), AST importer check, ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json under the unified predicate (warning_count==0 and\
    \ critical_count==0 and max_severity<=0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical\
    \ deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts,\
    \ and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (10032), task_id ('exp10032-capstone'), milestone ('2026.12.845'),\
    \ gate_policy ('current_milestone_only_v1'), random_seed (10032), reproducibility_checksum, verdict_class, honest_verdict,\
    \ health_run, target_model ('not_applicable_no_model_load'), MODEL_SPECS ([]), inference_substrate_class ('no_model_load'),\
    \ verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ reconciliation_ready_score, g1, g2, g3, g4, paper_ready, unmet_gates, identity_issues, authentication_issues, historical_lineage_count\
    \ (56), truthfulqa_cohort_and_shards_summary, truthfulqa_science_summary, causal_pad_shift_and_cost_summary, truthfulqa_rust_parity_summary,\
    \ fourteen_benchmark_synthesis_summary, shifted_learning_summary, victris_summary, outcome_rows, continuation_decisions,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_10032_v845_capstone.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
