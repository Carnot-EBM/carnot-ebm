# Carnot Research Roadmap v835: V834 Retained Runtime & 6-Source Transfer Heads (GSM-Plus+PRMBench+FEVER+QA+Dialogue+General), Unexposed HaluEval/summarization Faithfulness Authority & 3-Shard L_pad=512 GPU1 Logits, 900-Item Admission & Sealed TEST300 Primary-First Hierarchical FST-CP (n_min=29)/CFC-PAC/CiteGuard-FDR/e-Closure Audit, Grounded Shifted Self-Learning (qa->summarization), Summarization Native Service Cost & Pure-Rust Parity, and Victris v36

**Milestone:** 2026.12.835
**Created:** 2026-12-06 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.834, complete (`experiments_completed=13` in `results/operational_retro_2026_12_834.json`, `sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a`, `111.5 min` total, zero adversarial flags, zero identity issues). `Exp9874` contract, `Exp9875` `GSM-Plus` cohort authority, `Exp9876` Victris `v35_exp9876` (`max_tick_ms=3.824647 <= 1000ms`), `Exp9877`-`Exp9879` GPU1 shards, `Exp9880` 900-item admission (`max_abs_recompute_diff=0.0`), `Exp9881` `GSM-Plus` static & 5-source transfer heads (`fitted_heads` `sha256:5a22ff84d1e8b8f955cd8e2268fbe3c3273a7d065c99878d0f55b961552811c5`), `Exp9882` math-to-math shifted self-learning (`PRMBench -> GSM-Plus`, `0.0` exit-73 diff), `Exp9883` sealed `TEST300` audit (honest static null `-3.43pp` AUROC overall, positive perturbation slices on digit expansion `+4.11pp` and fraction conversion `+7.11pp`, online `adaptive_kan_tsl_refit` beating linear `adaptive_localized_energy` by `+1.39pp` AUROC `CI95 [+0.0054, +0.0227]` and `+0.0087` Brier `CI95 [+0.0041, +0.0133]`, math-to-math transfer beating all 4 non-math sources by `+11.16pp` to `+42.95pp`), `Exp9884` native service cost (`0.0` drift, `100%` parity, `2.94x` frozen-LLM Amdahl ceiling), `Exp9885` TAUTOLOGY-clean zero-unsafe pure-Rust parity (`6.66e-16` max diff, `15.96x` descriptive batch speedup, `0` unsafe), and `Exp9886` capstone (`milestone=2026.12.834`, G1-G4 all `true`, `unmet_gates=[]`, `identity_issues=[]` across all 13 rows) all passed cleanly under `gate_policy = current_milestone_only_v1`.
**Execution contract:** Exactly **13 tasks, Exp9887 through Exp9899**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V834 preserved queue](research-roadmap-v834-queue-preserved-20261206.yaml) (`sha256:6dd1420b3afd11667ceaedb710c4b1108968d9eb3ed6578fc4c34b9743816ace`) and [V834 preserved design](research-roadmap-v834-preserved-20261206.md) (`sha256:48498316bdf6afbcdc069ae5861adbe278e32dddecc4ac3bc5a47b567efbfc46`) are saved byte for byte alongside `openspec/change-proposals/v834-contract-inputs.json` (`sha256:2baef215622f345e8b35ba77610a0219af6b523387a948352e4f8feb0a9fa723`), `openspec/change-proposals/v834-capstone-inputs.json` (`sha256:df8871d098bd3aa7e36862c287369c41e039850a9ef4e5ceff81373e1b003f3d`), `results/operational_retro_2026_12_834.json` (`sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a`), and all V834 artifacts (`Exp9874`-`Exp9886`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V834 proved and why V835 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V834 Contract (`Exp9874`), Cohort (`Exp9875`), Shards (`Exp9877`-`Exp9879`), Admission (`Exp9880`), Cost (`Exp9884`), Pure-Rust (`Exp9885`), Capstone (`Exp9886`) | **ALL PASSED (`zero adversarial flags`, `zero identity issues`):** 13/13 tasks completed in `111.5 min`; `Exp9880` verified `0.0` float64 recompute diff across 90 raw `.npy` pairs; `Exp9884` proved `0.0` drift, `100%` parity, `2.94x` frozen-LLM Amdahl ceiling; `Exp9885` proved `6.66e-16` max diff, `15.96x` descriptive batch speedup, `0` unsafe; `Exp9886` confirmed G1-G4 all `true` and `identity_issues=[]` across all 13 rows. | V834 operational retro (`sha256:a1a18701...`) flagged missing durable GPU telemetry, disk-mtime timing fallback, and unquantified persistent-model vs cold-load savings across shards. V835 instruments explicit GPU telemetry, durable monotonic phase spans, and cold-vs-persistent amortization in `Exp9890`-`Exp9892` and `Exp9897`. |
| `GSM-Plus` Sealed `TEST300` Audit (`Exp9881`-`Exp9883`) | **PERTURBATION DISSECTION, ONLINE KAN-TSL WIN, AND EXACT `n_min=64` DIAGNOSIS:** Overall static `localized_contrastive_energy` (`0.8540` AUROC / `0.1554` Brier) stayed honest null vs `probability_length_rich` (`0.8883` / `0.1373`), winning digit expansion (`+4.11pp`) and fraction conversion (`+7.11pp`) while losing adding (`-16.00pp`) and reversing (`-12.77pp`) operations. Online `adaptive_kan_tsl_refit` (`0.8638` / `0.1488`) significantly beat linear `adaptive_localized_energy` (`+1.39pp` AUROC `CI95 [+0.0054, +0.0227]`, `+0.0087` Brier `CI95 [+0.0041, +0.0133]`) and legacy 1D (`+13.04pp`). Math-to-math transfer (`PRMBench -> GSM-Plus`, `0.7334`) beat every non-math transfer source by `+11.16pp` to `+42.95pp`. | `GAP-ORACLE-DISTINCT` stays open on overall static AUROC. Forensic audit proved `Pure-CAL150 FST-CP` failed `alpha=0.10`/`0.20` because 42-way Bonferroni (`delta=0.05/(14*3)=0.00119`) inflated `n_min` from `29` to `64` at `alpha=0.10` and `14` to `31` at `alpha=0.20` (failing `1/34` `CAL150` errors despite `2.94%` error rate), while `e-Closure` controlled marginal wrong-submission loss (`24.5%` conditional error). V835 fixes this with **Primary-First Hierarchical Gatekeeping `FST-CP`** (`delta_primary=0.05`, `n_min=29` at `alpha=0.10`) on unexposed document-grounded `HaluEval/summarization`. |
| Victris `v35_exp9876` (`Exp9876`) | **PASSED OFFLINE (`victris_v35_ready_score=1`, `verdict_class=null`, `max_tick_ms=3.824647 <= 1000ms`):** qualified `CCT` (`2609.10737`), `Conformal Thinking` (`2602.03814`), `ORCA` (`2604.01170`), and `CSPO` across 35 generations. | Offline only (`arena-sim` absent); does not yet include `CFC-PAC` (`2603.27403`), `CiteGuard` Conformal FDR (`2609.15830`), `Paraphrase-Aware UQ` (`2610.04239`), or `DUET` (`2611.29269`). V835 `Exp9889` advances Victris to `v36_exp9889`. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (`GAP-ORACLE-DISTINCT`) + Primary-First Hierarchical `FST-CP` (`n_min=29` at `delta_primary=0.05`) on Document-Grounded Summarization (`pminervini/HaluEval` `summarization`):** Carnot has audited 6 domains (`HaluEval/general`, `dialogue`, `qa`, `FEVER`, `PRMBench_Preview`, `GSM-Plus`), yet `GAP-ORACLE-DISTINCT` remains open on overall static AUROC and `Pure-CAL` conditional `FST-CP` at `alpha=0.10` failed in V834 due to 42-way Bonferroni inflating `n_min` to `64`. Cached `pminervini/HaluEval` `summarization` (`halu_eval-data.arrow`, `sha256:0207d029e4d3a36d69dc81766949f97b3fd0bb48e0755e476482095998161fc4`) completes the 4-split HaluEval family with zero cheap executable oracle: `1,596` unique `<=512` `Qwen3.8-27B`-token documents (`29` prior-shingle overlaps auto-rejected against `Exp9738`-`Exp9875`, leaving `1,567` clean unexposed documents, median doc `343` tokens, right vs hallucinated summary `56.7` vs `65.1` tokens, raw length AUROC `0.6008`). `Exp9888` seals 900 unique-document items (`TRAIN450/CAL150/TEST300`, stratified across 3 summary-length tertiles); `Exp9890`-`Exp9893` collect and admit all 900 items (`1,800` GPU1 forwards, `90` raw `.npy` pairs, `diff<=1e-12`); `Exp9894` seals 15 arms (8 summarization + 7 zero-shot 6-source transfer) with **Primary-First Hierarchical Pure-`CAL150` OOF-Quantile `FST-CP`** (`delta_primary=0.05`, `n_min=29` at `alpha=0.10`), **`CFC-PAC`** (`2603.27403`), **`CiteGuard` BH-FDR** (`2609.15830`), and marginal **`e-Closure`** (`2610.35821`); and `Exp9896` opens `TEST300` once (`N=300`, 10,000 draws, `seed=9888`).
2. **FR-06 / FR-11: Grounded-to-Grounded Continuous Self-Learning (`V830 QA -> HaluEval/summarization`) and Victris `v36_exp9889`:** `Exp9889` advances Victris to `v36_exp9889` integrating **`CFC-PAC` Conditional Factuality Control (`2603.27403`, CVPR 2026)**, **`CiteGuard` Conformal FDR (`2609.15830` / ICML 2026)**, **Paraphrase-Aware Conformal UQ (`2610.04239`, Oct 2026)**, **`DUET` Dually Constrained Continual Projection (`2611.29269`, Nov 2026)**, and 36-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9895` runs causal delayed-block continuous self-learning across a grounded-to-grounded shift (`V830 HaluEval/qa prior -> HaluEval/summarization STREAM450`, 15 blocks of 30) testing replication of V829's shifted-learning win and V834's nonlinear `adaptive_kan_tsl_refit` win with local helper isolation, real E2E-020 exit-73 crash recovery (`0.0` diff), and non-interfering V835 (`CFC-PAC`/`CiteGuard-FDR`/`Paraphrase-UQ`/`DUET`/`Screened-HardNet++`) + V834-V825 shadows.
3. **FR-05 / FR-08 / NFR-01 / NFR-02: Native `flash_attn=True` Summarization Complete-Service Cost (with Persistent-Model vs Cold-Load Breakdown), V834 Retro Telemetry, and TAUTOLOGY-Clean Pure-Rust Parity:** `Exp9897` benchmarks 3 fresh GPU1 processes on the first 100 sealed `HaluEval/summarization` `TEST300` items (`0.0` drift, `100%` parity, explicit cold-load vs persistent-model steady-state amortization per V834 retro action #3, durable `gpu_telemetry` with explicit `status`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, monotonic phase profiler spans) plus 2026 external hardware/Rust leads (`2611.11543`, `2603.03719`, `2611.41793`, `dcharlot-physicalai-bmi/efa`, `ferrotherm`, `kan-rust`, `burn-efficient-kan`, `jaxKAN`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph`). `Exp9898` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9898.rs`, `<=1e-12` across all 900 items and all 15 heads including Primary-First `FST-CP`/`CFC-PAC`/`CiteGuard-FDR`/`e-Closure`), and `Exp9899` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.835"`).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V835. Generator weights stay frozen.

## Research recorded before experiment design

The V835 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-06 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Conditional Factuality Controlled LLMs (`CFC` / `CFC-PAC`)* — Ye, Pan & Li ([`arXiv:2603.27403`](https://arxiv.org/abs/2603.27403), CVPR 2026) | Active controller in `Exp9889` (`v36_exp9889`), Lane B2 tertile-conditional thresholds in `Exp9894`/`Exp9896`/`Exp9898`, shadow in `Exp9895`, overhead in `Exp9897` | External 1000 ms reply gate only in `Exp9889`; never alters sealed `Exp9888` primary gates |
| *CiteGuard-RAG* ([`arXiv:2609.15830`](https://arxiv.org/abs/2609.15830)) & *CiteGuard Conformal FDR* (ICML 2026) | Active BH-FDR claim gate in `Exp9889`, sentence-span FDR diagnostic in `Exp9894`/`Exp9896`/`Exp9898`, shadow in `Exp9895`, overhead in `Exp9897` | Frozen GGUF weights unchanged; zero extra generation tokens (`generated_tokens=0`) |
| *Paraphrase-Aware Conformal UQ* ([`arXiv:2610.04239`](https://arxiv.org/abs/2610.04239)) & *DUET Dually Constrained Continual Projection* ([`arXiv:2611.29269`](https://arxiv.org/abs/2611.29269)) | Active controllers in `Exp9889`, non-interfering phrasing-variance and continual-retention shadows in `Exp9895`, overhead in `Exp9897` | Strictly diagnostic shadows in `Exp9895`; zero interference with learner state |
| *Screened HardNet++* ([`arXiv:2611.41793`](https://arxiv.org/abs/2611.41793)), *CONCOR* Contrastive Grounding Margin (HF 2026), *Distributed Digital Ising Cost Models* ([`arXiv:2611.11543`](https://arxiv.org/abs/2611.11543)), *Stochastic Ising NQS* ([`arXiv:2603.03719`](https://arxiv.org/abs/2603.03719)), `dcharlot-physicalai-bmi/efa` & `ferrotherm`, `VlaDexa/burn-efficient-kan`, `AndresCdo/kan-rust`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph` | `CONCOR` diagnostic grounding-margin slice in `Exp9888`/`Exp9893`/`Exp9896`; `Screened HardNet++` shadow in `Exp9895`; external hardware/Rust operation map in `Exp9897`; pure-Rust parity context in `Exp9898` | External leads only; zero local FPGA, ASIC, WebGPU, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained V826-V834 assets: Exp9774 L_pad=512 GPU1 runtime, Exp9881 GSM-Plus heads, Exp9868 PRMBench heads, Exp9838 FEVER heads, Exp9825 QA heads, Exp9812 dialogue heads, Exp9799 general heads, Exp9886 V834 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Primary-First Hierarchical FST-CP (delta_primary=0.05, n_min=29) + CFC-PAC (2603.27403) + CiteGuard FDR (2609.15830) + e-Closure (2610.35821) + Read-Only historical_contract_inputs.py"]
  C["Exp9887: V835 13-task contract, V780-V834 isolation, profiled phase spans & cached manifest parsing, retain 7 upstream assets"]
  A["Exp9888: Unexposed HaluEval/summarization cohort authority (900 unique docs, 3 length tertiles, <=512 tokens, 0 overlap vs Exp9738-Exp9875, passing cold replay)"]
  V["Exp9889: Victris v36 CFC-PAC (2603.27403), CiteGuard FDR (2609.15830), Paraphrase UQ (2610.04239), DUET (2611.29269), 36-Gen Conformal Elo"]
  SA["Exp9890: Summarization Shard A (0:300, 600 GPU1 forwards, 30 raw pairs, GPU telemetry & phase profiler)"]
  SB["Exp9891: Summarization Shard B (300:600, 600 GPU1 forwards, 30 raw pairs, GPU telemetry & phase profiler)"]
  SC["Exp9892: Summarization Shard C (600:900, 600 GPU1 forwards, 30 raw pairs, GPU telemetry & phase profiler)"]
  M["Exp9893: Clean 900-item Summarization admission + 90-pair float64 cold recompute (diff<=1e-12) + CONCOR margin features + zero label access"]
  S["Exp9894: Summarization prospective static & 6-source transfer heads (15 arms) + Primary-First Hierarchical FST-CP (n_min=29) + CFC-PAC + CiteGuard FDR + e-Closure + SAFER/SCoRE/SCRC"]
  L["Exp9895: Grounded shifted FR-11 self-learning (V830 QA prior -> Summarization STREAM450, adaptive_kan_tsl_refit) + E2E-020 exit-73 + V835-V825 shadows"]
  E["Exp9896: One-shot sealed Summarization TEST300 audit (N=300, 10k bootstrap, seed=9888, GAP-ORACLE-DISTINCT + Primary-First FST-CP/CFC-PAC/CiteGuard/e-Closure + 6-source transfer + CONCOR)"]
  K["Exp9897: Native flash_attn=True L_pad=512 Summarization complete-service cost (3 GPU1 procs, 0.0 drift, 100% parity, cold-vs-persistent amortization, GPU telemetry & phase profiler) + external HW/Rust map"]
  R["Exp9898: TAUTOLOGY-clean zero-unsafe pure-Rust Summarization 15-head + Primary-First FST-CP/CFC-PAC/CiteGuard/e-Closure/SAFER/SCoRE/SCRC scorer (<=1e-12 parity on 900 items)"]
  Z["Exp9899: Unconditional 13-outcome V835 capstone reconciliation (assert milestone==2026.12.835 & task_id identity, profiled phase spans) preserving V789-V834 lineage"]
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
  C -. "static & 6-source transfer head authorities" .-> S
  C -. "online & QA-head authorities" .-> L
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

Labels stay strictly outside model inputs. `Exp9888` seals `HaluEval/summarization` `TRAIN450/CAL150/TEST300` roles before label assignment, `Exp9890`-`Exp9895`, `Exp9897`, and `Exp9898` keep `TEST300` labels strictly unopened, and `Exp9896` opens `TEST300` labels once after authenticating `Exp9894` and `Exp9895` seals. All four GPU tasks (`Exp9890`-`Exp9892`, `Exp9897`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V835 Contract (Retaining 7 Passed Upstream Assets), Unexposed `HaluEval/summarization` Authority, and Victris v36 (Exp9887–Exp9889)

`Exp9887` qualifies the 13-task V835 (`2026.12.835`) contract, isolates V780-V834 data-driven in `v835-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all seven passed upstream assets (`Exp9774` runtime, `Exp9881` GSM-Plus heads, `Exp9868` PRMBench heads, `Exp9838` FEVER heads, `Exp9825` QA heads, `Exp9812` dialogue heads, `Exp9799` general heads) plus `Exp9886` V834 lineage, and records profiled phase spans and cached manifest parsing.

`Exp9888` seals 900 completely unexposed unique-document faithfulness items from cached `pminervini/HaluEval` `summarization` (`sha256:0207d029e4d3a36d69dc81766949f97b3fd0bb48e0755e476482095998161fc4`, `1,567` clean eligible docs `<=512` `Qwen3.8-27B` tokens on both arms, `0` 12-word shingle overlap against `Exp9738`-`Exp9875`, `50/50` balanced faithful vs hallucinated summary, stratified across 3 summary-length tertiles, `TRAIN450/CAL150/TEST300`, 3 balanced 300-item shards, fresh `"9888:rank:"` ranking & `seed=9888`, explicit tokenizer-metadata `target_model`, pre-registered **Primary-First Hierarchical `FST-CP`** (`delta_primary=0.05`, `n_min=29`) + **`CFC-PAC` (`2603.27403`)** + **`CiteGuard` BH-FDR (`2609.15830`)** + **`e-Closure` (`2610.35821`)** + **`CONCOR`** diagnostic anchor, and passing in-run `outside_checkout_cold_replay`).

`Exp9889` advances FR-11 continuous self-learning in Victris from `v35_exp9876` to `v36_exp9889` without modifying older Victris modules, integrating **`CFC-PAC` Conditional Factuality Control (`2603.27403`)**, **`CiteGuard` Conformal FDR (`2609.15830`)**, **Paraphrase-Aware Conformal UQ (`2610.04239`)**, **`DUET` Dually Constrained Continual Projection (`2611.29269`)**, and 36-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — Complete 3-Shard Deterministic `L_pad=512` `HaluEval/summarization` GPU1 Logits and Clean 900-Item Admission (Exp9890–Exp9893)

`Exp9890`, `Exp9891`, and `Exp9892` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three `HaluEval/summarization` shards (`0:300`, `300:600`, `600:900`; 600 live GPU1 forwards and 30 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, durable `gpu_telemetry` with explicit `status`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, disjoint monotonic phase spans covering `model_setup`/`forward_pass`/`output_persistence`/`validation`/`orchestration`, and explicit `milestone`/`task_id`/`experiment_id` owned assertions).

`Exp9893` admits all 900 `HaluEval/summarization` dual-pass items across Shards A/B/C, cold-recomputes all 90 archived raw `.npy` pairs in float64 (`max_abs_recompute_diff <= 1e-12`), enforces `label_access_count=0`, verifies `CONCOR` Contrastive Grounding Margin and sentence-span localized lift schemas, and publishes hashed static (`TRAIN450/CAL150/TEST300`) and online (`STREAM450` = 15 blocks of 30) views.

## Phase 3 — `HaluEval/summarization` Prospective Static & 6-Source Transfer Heads (Primary-First Hierarchical `FST-CP` + `CFC-PAC` + `CiteGuard` FDR + `e-Closure`), Grounded Shifted Self-Learning (`QA -> Summarization`), and Sealed `TEST300` Audit (Exp9894–Exp9896)

`Exp9894` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `HaluEval/summarization` `TRAIN450/CAL150`, sealing 15 prospective arms (8 summarization-trained arms including `kan_tsl_energy` anchored by `2503.01195` & `KAEM` `2506.14167` + 7 zero-shot 6-source transfer arms from `GSM-Plus/PRMBench/FEVER/QA/dialogue/general -> summ`), comparing Lane A (`SAFER`/`SCoRE`/`SCRC`) against **Lane B1 (Primary-First Hierarchical Pure-`CAL150` OOF-Quantile `FST-CP`: full `delta_primary=0.05` on single primary `localized_contrastive_energy` -> `n_min=29` at `a=0.10`, `14` at `a=0.20`, `6` at `a=0.40`, zero `CAL150` leakage)**, **Lane B2 (`CFC-PAC` `2603.27403` conditional tertile thresholds + `CiteGuard` BH-FDR `2609.15830`)**, and **Lane B3 (`2610.35821` marginal `e-Closure`)** strictly before `TEST300` access.

`Exp9895` runs causal delayed-block FR-11 shifted continuous self-learning (**grounded-to-grounded shift: `V830 HaluEval/qa prior -> HaluEval/summarization STREAM450`**, 15 blocks of 30) with local helper isolation, full-vector `adaptive_kan_tsl_refit` (testing replication of V829's shifted-learning win and V834's `+1.39pp` nonlinear win), real fresh-subprocess E2E-020 exit-73 crash recovery (`0.0` diff), and non-interfering V835 (`CFC-PAC`/`CiteGuard-FDR`/`Paraphrase-UQ`/`DUET`/`Screened-HardNet++`) + V834-V825 shadows.

`Exp9896` authenticates `Exp9894` and `Exp9895` prediction seals before opening `Exp9888`'s `HaluEval/summarization` `TEST300` labels once (`N=300`, 10,000 paired bootstrap draws, `seed=9888`, `tail=0.025`), auditing `GAP-ORACLE-DISTINCT`, **Primary-First Hierarchical Pure-`CAL150` OOF-Quantile `FST-CP`** (`alpha=0.10` conditional risk breakthrough test at `n_min=29`) vs `CFC-PAC` (`2603.27403`) vs `CiteGuard` BH-FDR (`2609.15830`) vs `e-Closure` (`2610.35821`) vs `SAFER`/`SCoRE`/`SCRC`, 6-source transfer (`QA`/`dialogue`/`FEVER` vs `PRMBench`/`GSM-Plus` vs `general`), grounded shifted self-learning, all 3 summary-length tertiles, `CONCOR` Contrastive Grounding Margin diagnostics, `2606.29054` CRC feasibility, and all 300 per-unit rows.

## Phase 4 — Native `flash_attn=True` `HaluEval/summarization` Complete-Service Cost (with Cold-vs-Persistent Amortization), TAUTOLOGY-Clean Pure-Rust Parity, and Unconditional V835 Capstone (Exp9897–Exp9899)

`Exp9897` benchmarks 3 fresh GPU1 processes on the first 100 sealed `HaluEval/summarization` `TEST300` items (`600` live forwards, `0.0` drift, `100%` native parity, durable `gpu_telemetry` with explicit `status`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, explicit cold-load vs persistent-model steady-state amortization per V834 retro action #3, explicit monotonic phase profiler spans), measures V835 guard/adaptation overhead, computes Amdahl ceilings, and maps 2026 external hardware/Rust leads (`2611.11543`, `2603.03719`, `2611.41793`, `dcharlot-physicalai-bmi/efa`, `ferrotherm`, `kan-rust`, `burn-efficient-kan`, `jaxKAN`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph`).

`Exp9898` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9898.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all 900 admitted `HaluEval/summarization` items across all 15 heads (linear, KAN-TSL, SVGP-KAN, 6-source transfer) and every certification lane (**Primary-First Hierarchical `FST-CP` + `CFC-PAC` + `CiteGuard` FDR + `e-Closure` + `SAFER`/`SCoRE`/`SCRC`**) (`<=1e-12` float64 parity, `100%` decision agreement, zero label access, single top-level `max_abs_prob_diff_all_heads` + nested `parity_breakdown`, `0` unsafe).

`Exp9899` unconditionally reconciles all 13 V835 outcomes (`Exp9887`-`Exp9899`), recomputes stable G1-G4 via `scripts/publication_gate.py --json`, preserves V789-V834 lineage read-only with rollover-safe authentication, explicitly asserts `milestone == "2026.12.835"` and exact `task_id` identity on every outcome row, profiles reconciliation phase spans and cached manifest parsing, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V836.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 15-arm fitting + 5-fold OOF Primary-First Hierarchical Pure-`CAL150` `FST-CP` + `CFC-PAC` + `CiteGuard` FDR + `e-Closure` sweep, 10,000-draw bootstrap, real E2E-020 exit-73 recovery, Rust `cargo build --release`/`test`/`clippy`, and `HaluEval/summarization` cohort sealing. |
| Private disk | At least 15 GiB free for 90 fresh `HaluEval/summarization` raw dual-pass `.npy` logit pairs, hashed sidecars, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9890`-`Exp9892` Summarization Shards A/B/C and `Exp9897` Summarization service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`), logging explicit `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and monotonic phase profiler spans. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9890`-`Exp9892`, `Exp9897`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9889` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `2611.11543` 1M-spin digital Ising cost models, `2603.03719` stochastic Ising NQS, `2611.41793` Screened HardNet++, `dcharlot-physicalai-bmi/efa` & `ferrotherm`, `VlaDexa/burn-efficient-kan`, `AndresCdo/kan-rust`, `srigas/jaxKAN`, Extropic `Z1`/`THRML`/`Thermalizers`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (<=60s heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, explicitly asserts `milestone=="2026.12.835"`, exact `task_id`, and exact `experiment_id` in owned tests, emits explicit `target_model` provenance, durable monotonic `phase_timings_s`, and `runner_identity` (plus `gpu_telemetry`, `concurrent_model_count=1`, and `runner_selection` on GPU tasks), checks `adversarial_verify.py --json` via `verifier_check` (`max_severity==0`), and records required field `health_run`.

`Exp9887` uses Claude Opus (`max_turns=100`) for read-only contract isolation, phase profiling, and seven-asset retention. Formulaic `HaluEval/summarization` cohort sealing, Shards A/B/C, 900-item admission, and TAUTOLOGY-clean pure-Rust scorer parity (`Exp9888`, `Exp9890`, `Exp9891`, `Exp9892`, `Exp9893`, `Exp9898`) use Codex `gpt-6.1-sol`. Victris v36, prospective static/transfer energy, grounded shifted self-learning, sealed `TEST300` audit, native service cost, and capstone reconciliation (`Exp9889`, `Exp9894`, `Exp9895`, `Exp9896`, `Exp9897`, `Exp9899`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9887`, `Exp9889`, and `Exp9899` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9887-contract | None; authenticate own inputs |
| exp9888-summ-cohort-authority | exp9887-contract.contract_ready_score |
| exp9889-victris-cfc-citeguard-duet | None; authenticate own inputs |
| exp9890-summ-logits-a | exp9887-contract.v826_runtime_retained_score; exp9888-summ-cohort-authority.summ_cohort_authority_ready_score |
| exp9891-summ-logits-b | exp9887-contract.v826_runtime_retained_score; exp9888-summ-cohort-authority.summ_cohort_authority_ready_score |
| exp9892-summ-logits-c | exp9887-contract.v826_runtime_retained_score; exp9888-summ-cohort-authority.summ_cohort_authority_ready_score |
| exp9893-summ-admission | exp9888-summ-cohort-authority.summ_cohort_authority_ready_score; exp9890-summ-logits-a.summ_logits_a_ready_score; exp9891-summ-logits-b.summ_logits_b_ready_score; exp9892-summ-logits-c.summ_logits_c_ready_score |
| exp9894-summ-prospective-energy | exp9893-summ-admission.summ_admission_ready_score; exp9887-contract.static_methods_ready_score; exp9887-contract.v834_gsmplus_heads_retained_score; exp9887-contract.v833_prmbench_heads_retained_score; exp9887-contract.v831_fever_heads_retained_score; exp9887-contract.v830_qa_heads_retained_score; exp9887-contract.v829_dialogue_heads_retained_score; exp9887-contract.v828_general_heads_retained_score |
| exp9895-summ-shifted-self-learning | exp9893-summ-admission.summ_admission_ready_score; exp9887-contract.online_methods_ready_score; exp9887-contract.v830_qa_heads_retained_score |
| exp9896-summ-decision-audit | exp9893-summ-admission.summ_admission_ready_score; exp9894-summ-prospective-energy.summ_static_predictions_ready_score; exp9895-summ-shifted-self-learning.summ_online_predictions_ready_score |
| exp9897-summ-complete-cost | exp9887-contract.v826_runtime_retained_score; exp9894-summ-prospective-energy.summ_static_predictions_ready_score; exp9895-summ-shifted-self-learning.summ_online_predictions_ready_score |
| exp9898-summ-rust-parity | exp9893-summ-admission.summ_admission_ready_score; exp9894-summ-prospective-energy.summ_static_predictions_ready_score |
| exp9899-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9887 through Exp9899, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9887-contract | results/experiment_9887_v835_contract.json |
| 2 | 1 | exp9888-summ-cohort-authority | results/experiment_9888_v835_summ_cohort_authority.json |
| 3 | 1 | exp9889-victris-cfc-citeguard-duet | results/experiment_9889_v835_victris_cfc_citeguard_duet.json |
| 4 | 2 | exp9890-summ-logits-a | results/experiment_9890_v835_summ_logits_a.json |
| 5 | 2 | exp9891-summ-logits-b | results/experiment_9891_v835_summ_logits_b.json |
| 6 | 2 | exp9892-summ-logits-c | results/experiment_9892_v835_summ_logits_c.json |
| 7 | 2 | exp9893-summ-admission | results/experiment_9893_v835_summ_admission.json |
| 8 | 3 | exp9894-summ-prospective-energy | results/experiment_9894_v835_summ_prospective_energy.json |
| 9 | 3 | exp9895-summ-shifted-self-learning | results/experiment_9895_v835_summ_shifted_self_learning.json |
| 10 | 3 | exp9896-summ-decision-audit | results/experiment_9896_v835_summ_decision_audit.json |
| 11 | 4 | exp9897-summ-complete-cost | results/experiment_9897_v835_summ_complete_cost.json |
| 12 | 4 | exp9898-summ-rust-parity | results/experiment_9898_v835_summ_rust_parity.json |
| 13 | 4 | exp9899-capstone | results/experiment_9899_v835_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py --strict`, `audit_roadmap_gates.py`, `canonical_url_lint.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.835
milestone_title: V834 Retained Runtime & 6-Source Transfer Heads (GSM-Plus+PRMBench+FEVER+QA+Dialogue+General), Unexposed
  HaluEval/summarization Faithfulness Authority & 3-Shard L_pad=512 GPU1 Logits, 900-Item Admission & Sealed TEST300 Primary-First
  Hierarchical FST-CP (n_min=29)/CFC-PAC/CiteGuard-FDR/e-Closure Audit, Grounded Shifted Self-Learning (qa->summarization),
  Summarization Native Service Cost & Pure-Rust Parity, and Victris v36
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9887-contract
  title: 'Exp9887: Qualify 13-task V835 contract with read-only historical_contract_inputs.py (V780-V834 isolation), profiled
    phase spans & cached manifest parsing, and retain Exp9774 runtime plus all six passed transfer head authorities (Exp9881
    GSM-Plus, Exp9868 PRMBench, Exp9838 FEVER, Exp9825 QA, Exp9812 dialogue, Exp9799 general)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9887_v835_contract.json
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
  prompt: "CONTEXT:\nV834 (2026.12.834) completed all 13 tasks in 111.5 min with zero adversarial flags and zero identity\
    \ issues (results/operational_retro_2026_12_834.json, sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a).\
    \ All 13 tasks passed every technical, identity, telemetry, service-cost (Exp9884: 0.0 drift, 100% parity, 2.94x frozen-LLM\
    \ Amdahl ceiling), and pure-Rust parity (Exp9885: 6.66e-16 max diff, 15.96x descriptive batch speedup, 0 unsafe) gate,\
    \ and Exp9886 capstone confirmed G1-G4 all true and identity_issues=[] on all 13 rows. On sealed GSM-Plus TEST300 (Exp9883,\
    \ N=300), static localized_contrastive_energy (0.8540 AUROC / 0.1554 Brier) stayed honest null vs probability_length_rich\
    \ (0.8883 / 0.1373, -3.43pp AUROC), beating probability_length_rich on digit expansion (+4.11pp) and fraction conversion\
    \ (+7.11pp) while losing on adding (-16.00pp) and reversing (-12.77pp) operations. In online shifted self-learning (PRMBench\
    \ -> GSM-Plus), full-vector adaptive_kan_tsl_refit (0.8638 AUROC / 0.1488 Brier) significantly beat linear adaptive_localized_energy\
    \ (+1.39pp AUROC CI95 [+0.0054, +0.0227], +0.0087 Brier CI95 [+0.0041, +0.0133]) and legacy 1D (+13.04pp). Forensic audit\
    \ of Exp9883 isolated one exact certification defect: applying 42-way Bonferroni (delta=0.05/(14*3)=0.00119) to the single\
    \ pre-registered primary arm inflated Clopper-Pearson n_min from 29 to 64 at alpha=0.10 (requiring 64/75 clean CAL150\
    \ items with 0 errors) and from 14 to 31 at alpha=0.20 (failing 1/34 errors despite 2.94% error rate), while 2610.35821\
    \ e-Closure controlled marginal wrong-submission loss rather than conditional accepted risk.\nAll preserved and retained\
    \ assets on disk:\n- Preserved V834 design: openspec/change-proposals/research-roadmap-v834-preserved-20261206.md (sha256:48498316bdf6afbcdc069ae5861adbe278e32dddecc4ac3bc5a47b567efbfc46)\n\
    - Preserved V834 queue: openspec/change-proposals/research-roadmap-v834-queue-preserved-20261206.yaml (sha256:6dd1420b3afd11667ceaedb710c4b1108968d9eb3ed6578fc4c34b9743816ace)\n\
    - V834 contract inputs: openspec/change-proposals/v834-contract-inputs.json (sha256:2baef215622f345e8b35ba77610a0219af6b523387a948352e4f8feb0a9fa723)\n\
    - V834 capstone inputs: openspec/change-proposals/v834-capstone-inputs.json (sha256:df8871d098bd3aa7e36862c287369c41e039850a9ef4e5ceff81373e1b003f3d)\n\
    - V834 capstone: results/experiment_9886_v834_capstone.json (sha256:39ab6f62029b3954652d3fc5c9519579bb050e9f8cc893ace0a7f44faf1b9e8c)\n\
    - Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9799 frozen general heads: results/experiment_9799_v828_prospective_contrastive_energy.json (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d)\n\
    - Exp9812 frozen dialogue heads: results/experiment_9812_v829_dialogue_prospective_energy.json (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711)\n\
    - Exp9825 frozen QA heads: results/experiment_9825_v830_qa_prospective_energy.json (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a)\n\
    - Exp9838 frozen FEVER heads: results/experiment_9838_v831_fever_prospective_energy.json (sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830)\n\
    - Exp9868 frozen PRMBench heads: results/experiment_9868_v833_prmbench_prospective_energy.json (sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75)\n\
    - Exp9881 frozen GSM-Plus heads: results/experiment_9881_v834_gsmplus_prospective_energy.json (sha256:6d33b9de43366db801d585558a7cdd25b214f1ec7be43cc3e0ca84452d3e0e1c,\
    \ fitted_heads sha256:5a22ff84d1e8b8f955cd8e2268fbe3c3273a7d065c99878d0f55b961552811c5)\n\nEXISTING CODE TO READ FIRST:\n\
    - python/carnot/reporting/v834_contract.py (READ-ONLY passed V834 reference)\n- python/carnot/reporting/v834_contract_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9874_v834_contract.py (READ-ONLY)\n- openspec/change-proposals/v834-contract-inputs.json\
    \ (READ-ONLY)\n- python/carnot/reporting/historical_contract_inputs.py (READ-ONLY; NEVER modify)\n- research-roadmap.yaml\
    \ and openspec/change-proposals/research-roadmap-vNEXT.md (active V835 contract once activated)\n\nTASK:\nQualify the\
    \ 13-task V835 (2026.12.835) contract (Exp9887-Exp9899) without modifying historical_contract_inputs.py or any pre-existing\
    \ shared Python module.\n1. Create ONLY new V835-owned files:\n   - openspec/capabilities/v835-contract-9887/spec.md\n\
    \   - openspec/change-proposals/v835-contract-inputs.json\n   - python/carnot/reporting/v835_contract_evidence.py\n  \
    \ - python/carnot/reporting/v835_contract.py\n   - scripts/experiments/experiment_9887_v835_contract.py\n   - tests/python/test_v835_contract_9887.py\n\
    2. Isolate V780-V834 historical lineage data-driven inside openspec/change-proposals/v835-contract-inputs.json (reading\
    \ historical_contract_inputs.py read-only and authenticating Exp9886 + preserved V834 design/queue). Assert historical_contract_inputs.py\
    \ is unmodified.\n3. Verify exact byte-for-byte embedded YAML parity between research-roadmap.yaml (activated V835 queue)\
    \ and openspec/change-proposals/research-roadmap-vNEXT.md, verify all 13 tasks Exp9887-Exp9899, verify prompt brace formatting,\
    \ verify all structured gated_on fields match upstream REQUIRED ARTIFACT FIELDS, and verify four-field prior_failures\
    \ compliance.\n4. Directly authenticate and retain all seven passed upstream assets (Exp9774 runtime, Exp9799 general\
    \ heads, Exp9812 dialogue heads, Exp9825 QA heads, Exp9838 FEVER heads, Exp9868 PRMBench heads, Exp9881 GSM-Plus heads)\
    \ plus V834 lineage (Exp9886) and method authorities (source_ready_score, static_methods_ready_score, online_methods_ready_score,\
    \ replay_authority_ready_score).\n5. Address V834 retro actions: record explicit disjoint monotonic phase_timings_s (launch,\
    \ input_load, validation, compute, publication) and profile content-hash-validated cached manifest parsing vs uncached\
    \ parsing (reported measurement only; never a pass/fail gate).\n6. Use AST-only import inspection so zero pre-existing\
    \ modules import V835 files. Assert milestone == \"2026.12.835\", task_id == \"exp9887-contract\", and experiment_id ==\
    \ 9887 in owned tests.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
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
    \ emit a flushed progress line (`print(..., flush=True)`) before and after reading.\n2. Create openspec/capabilities/v835-contract-9887/spec.md\
    \ and openspec/change-proposals/v835-contract-inputs.json isolating V780-V834 lineage and all retained upstream SHA256\
    \ pins; print a flushed progress line.\n3. Implement python/carnot/reporting/v835_contract_evidence.py and python/carnot/reporting/v835_contract.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n4. Implement scripts/experiments/experiment_9887_v835_contract.py\
    \ and tests/python/test_v835_contract_9887.py in chunks of <=200 lines with flushed progress messages between tool calls.\n\
    5. Run all owned gating checks (pytest with 100.0 percent statement coverage, ruff check, ruff format --check, mypy --strict,\
    \ spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint\
    \ --strict) and emit a flushed progress line before and after each check.\n6. Run the time-limited post-gate health_run\
    \ (affects_gate=false), publish results/experiment_9887_v835_contract.json, and print a final flushed summary line.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.835\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Record durable task-local\
    \ start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9887), task_id\
    \ (\"exp9887-contract\"), milestone (\"2026.12.835\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v835_contract\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed, reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, cached_manifest_profile, health_run.\n- honest_verdict:\
    \ complete_positive_v835_contract or complete_disqualified_v835_contract.\n- verdict_class: positive | disqualified |\
    \ blocked | null | partial.\n- contract_ready_score: integer 0/1.\n- v826_runtime_retained_score: integer 0/1.\n- v828_general_heads_retained_score:\
    \ integer 0/1.\n- v829_dialogue_heads_retained_score: integer 0/1.\n- v830_qa_heads_retained_score: integer 0/1.\n- v831_fever_heads_retained_score:\
    \ integer 0/1.\n- v833_prmbench_heads_retained_score: integer 0/1.\n- v834_gsmplus_heads_retained_score: integer 0/1.\n\
    - v834_lineage_retained_score: integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score: integer\
    \ 0/1.\n- online_methods_ready_score: integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- historical_contract_inputs_unmodified\
    \ (true), preserved_v834_reference, retained_exp9774_reference, retained_exp9799_reference, retained_exp9812_reference,\
    \ retained_exp9825_reference, retained_exp9838_reference, retained_exp9868_reference, retained_exp9881_reference, rows,\
    \ per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9887_v835_contract.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9888-summ-cohort-authority
  title: 'Exp9888: Seal 900 completely unexposed unique-document HaluEval/summarization faithfulness items (1,567 clean docs
    <=512 Qwen3.8-27B tokens, 0 overlap vs Exp9738-Exp9875, 50/50 faithful vs hallucinated summary, TRAIN450/CAL150/TEST300,
    Primary-First Hierarchical FST-CP n_min=29 + CFC-PAC + CiteGuard-FDR + e-Closure + CONCOR)'
  phase: 1
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9888_v835_summ_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9887-contract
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
  prompt: 'CONTEXT:

    V835 completes the 4-split HaluEval benchmark family (general, dialogue, qa, summarization) on a genuine document-grounded
    faithfulness task with zero cheap executable oracle.

    Direct disk verification with the frozen unsloth/Qwen3.8-27B-GGUF tokenizer (vocab_only=True, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)
    confirmed cached pminervini/HaluEval summarization (/home/ianblenke/.cache/huggingface/datasets/pminervini___halu_eval/summarization/0.0.0/12a856119f03975a94509091e8cada3e6be6ead7/halu_eval-data.arrow,
    sha256:0207d029e4d3a36d69dc81766949f97b3fd0bb48e0755e476482095998161fc4, 10,000 rows) yields 1,596 unique documents fitting
    <=512 tokens on both conditional (Document + Summary) and unconditional (Summary) arms (median doc=343 tokens, right_summary
    mean=56.7 vs hallucinated_summary mean=65.1, raw length AUROC=0.6008). Scanning all 10 prior cohort rosters (Exp9738,
    Exp9750, Exp9763, Exp9794, Exp9804, Exp9817, Exp9830, Exp9843, Exp9862, Exp9875) rejects 29 overlapping documents and
    leaves 1,567 completely unexposed unique documents (>=900 for TRAIN450/CAL150/TEST300).

    V834 Exp9883 isolated one exact certification defect: applying 42-way Bonferroni (delta=0.05/(14*3)=0.00119) to the single
    primary arm inflated Clopper-Pearson n_min from 29 to 64 at alpha=0.10. V835 preregisters Primary-First Hierarchical Gatekeeping
    FST-CP allocating full delta_primary=0.05 to the single pre-registered primary arm (n_min=29 at alpha=0.10, 14 at alpha=0.20,
    6 at alpha=0.40) while keeping all secondary arms strictly diagnostic or family-adjusted.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_cohort_authority_9875.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9875_v834_gsmplus_cohort_authority.py (READ-ONLY)

    - python/carnot/reporting/halueval_general_cohort_9763.py (READ-ONLY shared shingle/reference utilities)


    TASK:

    Create ONLY new V835-owned files to seal 900 unexposed unique-document HaluEval/summarization items without running inference
    or opening TEST300 labels:

    - openspec/capabilities/v835-summ-cohort-authority-9888/spec.md

    - python/carnot/reporting/summ_cohort_authority_9888.py

    - scripts/experiments/experiment_9888_v835_summ_cohort_authority.py

    - tests/python/test_v835_summ_cohort_authority_9888.py

    1. Load cached pminervini/HaluEval summarization strictly offline (HF_DATASETS_OFFLINE=1), verify cache path and sha256:0207d029e4d3a36d69dc81766949f97b3fd0bb48e0755e476482095998161fc4,
    deduplicate by normalized document SHA256 (independent unit = unique document).

    2. Run fast bounded 12-word NFKC/casefold prose-body shingle exclusion against all 10 prior cohorts PRIOR = (9738, 9750,
    9763, 9794, 9804, 9817, 9830, 9843, 9862, 9875), rejecting every overlapping document.

    3. Verify exact frozen Qwen3.8-27B tokenization (vocab_only=True, no inference, inference_invoked=false, inference_weights_loaded=false)
    so BOTH conditional ("Document:\n...\n\nSummary:\n...") and unconditional ("Summary:\n...") prompts fit <=512 tokens with
    explicit answer_start/answer_end token spans.

    4. Deterministically rank eligible clean unique documents using fresh sha256("9888:rank:" + document_sha256) and seed=9888;
    select 900 items stratified evenly across 3 summary-length tertiles (300 short, 300 medium, 300 long) into TRAIN450 (450),
    CAL150 (150), TEST300 (300) across 3 balanced 300-item shards (A: 0:300, B: 300:600, C: 600:900).

    5. Seal the label-free public role roster and pre-registered protocol BEFORE assigning binary candidate arms (50/50 balanced:
    450 right_summary label=0 vs 450 hallucinated_summary label=1, balanced 225/225 TRAIN450, 75/75 CAL150, 150/150 TEST300,
    balanced per tertile) into separate hashed evaluator_labels.json vault (kept unopened).

    6. Pre-register all V835 hypotheses in protocol.json: primary localized_contrastive_energy vs fair probability_length_rich;
    Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP (delta_primary=0.05 -> n_min=29 at alpha=0.10, 14 at alpha=0.20,
    6 at alpha=0.40, zero CAL150 leakage); Lane B2 CFC-PAC (2603.27403) conditional tertile thresholds + CiteGuard BH-FDR
    (2609.15830); Lane B3 marginal e-Closure (2610.35821); Lane A SAFER/SCoRE/SCRC; CONCOR Contrastive Grounding Margin diagnostic;
    6-source transfer matrix.

    7. Pass in-run outside_checkout_cold_replay and verify explicit target_model tokenizer-metadata provenance.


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-cohort-authority-9888/spec.md and implement python/carnot/reporting/summ_cohort_authority_9888.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9888_v835_summ_cohort_authority.py and tests/python/test_v835_summ_cohort_authority_9888.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Execute the cohort sealing CLI with flushed heartbeats during tokenization and exposure scanning, verifying 900 sealed
    items, 0 overlap, and passing outside_checkout_cold_replay.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking health_run
    and publish results/experiment_9888_v835_summ_cohort_authority.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9888), task_id ("exp9888-summ-cohort-authority"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("no_model_load_v835_summ_cohort_authority"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model (tokenizer-metadata dict with inference_invoked=false, inference_weights_loaded=false,
    GGUF sha256), generated_tokens (0), verifier_is_oracle (false), random_seed (9888), reproducibility_checksum, methodology,
    runner_identity, phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_positive_v835_summ_cohort_authority or complete_disqualified_v835_summ_cohort_authority.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - summ_cohort_authority_ready_score: integer 0/1.

    - item_count (900), unique_document_count (900), eligible_candidate_count (>=900), max_total_tokens (<=512), prose_shingle_overlap_count
    (0), roles_sealed_before_label_access (true), public_roster_reference, protocol_reference, evaluator_labels_reference,
    outside_checkout_cold_replay, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9888_v835_summ_cohort_authority.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9889-victris-cfc-citeguard-duet
  title: 'Exp9889: Advance Victris continuous self-learning (FR-11) to v36_exp9889 with CFC-PAC Conditional Factuality Control
    (2603.27403, CVPR 2026), CiteGuard Conformal FDR (2609.15830 / ICML 2026), Paraphrase-Aware Conformal UQ (2610.04239),
    DUET Dually Constrained Continual Projection (2611.29269), and 36-generation Conformal Elo'
  phase: 1
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9889_v835_victris_cfc_citeguard_duet.json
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

    In V834, Exp9876 qualified Victris v35_exp9876 cleanly offline (victris_v35_ready_score=1, verdict_class=null, max_tick_ms=3.824647
    <= 1000ms, results/experiment_9876_v834_victris_cct_conformal_thinking_orca.json, sha256:8af4611473772407de2b97842bc31813fa57ae2d09582749e941fd485d0b350b).

    V835 advances FR-11 continuous self-learning in Victris to v36_exp9889 by integrating four verified 2026 conformal and
    continual-learning controllers from the V835 literature scan:

    1. CFC-PAC Conditional Factuality Control (arXiv:2603.27403, CVPR 2026): feature-conditional quantile threshold with PAC
    finite-sample stability margin replacing a single global cutoff across difficulty strata.

    2. CiteGuard Conformal FDR Claim Gate (arXiv:2609.15830 / ICML 2026): conformal p-value + Benjamini-Hochberg false-discovery-rate
    filter over multi-claim action rationales.

    3. Paraphrase-Aware Conformal UQ (arXiv:2610.04239, Oct 2026): variance-stabilized nonconformity aggregation under meaning-preserving
    state/input perturbations.

    4. DUET Dually Constrained Continual Projection (arXiv:2611.29269, Nov 2026): bidirectional null-space projection preserving
    old-regime constraints while adapting to new-regime feedback.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/victris_cct_conformal_thinking_orca_9876.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9876_v834_victris_cct_conformal_thinking_orca.py (READ-ONLY)


    TASK:

    Create ONLY new V835-owned files (NEVER modify any older Victris module):

    - openspec/capabilities/v835-victris-cfc-citeguard-duet-9889/spec.md

    - python/carnot/reporting/victris_cfc_citeguard_duet_9889.py

    - scripts/experiments/experiment_9889_v835_victris_cfc_citeguard_duet.py

    - tests/python/test_v835_victris_cfc_citeguard_duet_9889.py

    1. Implement deterministic v36_exp9889 policy incorporating CFC-PAC (2603.27403), CiteGuard BH-FDR (2609.15830), Paraphrase-Aware
    Conformal UQ (2610.04239), DUET dual projection (2611.29269), and 36-generation Conformal Elo rating calibration.

    2. Enforce the external Victris 1000 ms reply budget gate (max_tick_ms <= 1000.0); do NOT assert tighter internal tick
    bounds.

    3. Keep honest offline framing: if arena-sim wheel is absent, emit heldout_matches_played=0, verdict_class="null", and
    honest_verdict="complete_null_victris_v36_cfc_citeguard_duet" with victris_v36_ready_score=1. State explicit methodological
    assumptions and limitations for every controller.

    4. Use AST-only import inspection so zero pre-existing modules import V835 files.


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-victris-cfc-citeguard-duet-9889/spec.md and implement python/carnot/reporting/victris_cfc_citeguard_duet_9889.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9889_v835_victris_cfc_citeguard_duet.py and tests/python/test_v835_victris_cfc_citeguard_duet_9889.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run the Victris v36 qualification CLI with flushed phase heartbeats, verify max_tick_ms <= 1000.0 and 36-generation
    Conformal Elo calibration.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking
    health_run and publish results/experiment_9889_v835_victris_cfc_citeguard_duet.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9889), task_id ("exp9889-victris-cfc-citeguard-duet"), milestone ("2026.12.835"), run_date, duration_s,
    gate_policy ("current_milestone_only_v1"), inference_substrate ("no_model_load_victris_v36"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model ("not_applicable_no_model_load"), generated_tokens (0), verifier_is_oracle
    (false), random_seed (9889), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis,
    health_run.

    - honest_verdict: complete_null_victris_v36_cfc_citeguard_duet or complete_positive_victris_v36_cfc_citeguard_duet or
    complete_disqualified_victris_v36_cfc_citeguard_duet.

    - verdict_class: null | positive | disqualified | blocked | partial (must be null when heldout_matches_played == 0).

    - victris_v36_ready_score: integer 0/1.

    - generation_count (36), max_tick_ms (<=1000.0), heldout_matches_played, cfc_pac_summary_2603_27403, citeguard_fdr_summary_2609_15830,
    paraphrase_uq_summary_2610_04239, duet_projection_summary_2611_29269, conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage,
    gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9889_v835_victris_cfc_citeguard_duet.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9890-summ-logits-a
  title: 'Exp9890: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for HaluEval/summarization Shard A
    (0:300, 600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check, explicit GPU telemetry & monotonic phase profiler)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9890_v835_summ_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9887-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9888-summ-cohort-authority
    artifact_field: summ_cohort_authority_ready_score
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
  prompt: 'CONTEXT:

    Exp9887 retained Exp9774''s qualified L_pad=512 GPU1 runtime (gpu1_fa_fp32_nographs_nb512, CUDA_VISIBLE_DEVICES=1, GGML_CUDA_DISABLE_GRAPHS=1,
    GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, 0/200 glitches, 0.0 cross-process
    drift) and Exp9888 sealed 900 unexposed HaluEval/summarization items across 3 balanced 300-item shards with evaluator
    labels unopened.

    V834 operational retro (sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a) flagged durable task-scoped
    GPU telemetry (with explicit unavailable/observed status, concurrent_model_count=1, runner_selection) and disjoint monotonic
    phase profiler spans (model_setup, forward_pass, output_persistence, validation, orchestration) on all logit-collection
    tasks.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_logits_a_9877.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9877_v834_gsmplus_logits_a.py (READ-ONLY)

    - results/experiment_9888_v835_summ_cohort_authority.json (upstream public roster reference; NEVER open evaluator_labels.json)


    TASK:

    Create ONLY new V835-owned files to collect deterministic dual-pass L_pad=512 GPU1 logits for HaluEval/summarization Shard
    A (0:300):

    - openspec/capabilities/v835-summ-logits-a-9890/spec.md

    - python/carnot/reporting/summ_logits_a_9890.py

    - scripts/experiments/experiment_9890_v835_summ_logits_a.py

    - tests/python/test_v835_summ_logits_a_9890.py

    1. Authenticate Exp9887 (v826_runtime_retained_score==1), Exp9774 runtime config, and Exp9888 public_roster.json (SHA256
    verified; NEVER open evaluator_labels.json; label_access_count=0).

    2. Acquire exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1) and run deterministic teacher-forced dual-pass forwards
    (conditional Document+Summary and unconditional Summary, memory-cleared between passes, generated_tokens=0) over all 300
    items in Shard A (0:300, 600 live forwards total), archiving 30 evenly spaced raw float32 .npy logit pairs with SHA256
    hashes and verifying bit-exact 0.0 spot-check logit error.

    3. Extract full localized contrastive energy, probability/length, tail-span, and CONCOR grounding-margin raw token statistics
    per item without accessing labels.

    4. Record explicit gpu_telemetry (with availability status, GPU1 device index, memory/utilization samples or explicit
    unavailable reason, concurrent_model_count=1, runner_selection="single_gpu_leased_gpu1") and disjoint monotonic phase_timings_s
    (model_setup, forward_pass, output_persistence, validation, orchestration).

    5. Check adversarial_verify.py --json via verifier_check (max_severity==0) and pass outside_checkout_cold_replay.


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-logits-a-9890/spec.md and implement python/carnot/reporting/summ_logits_a_9890.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9890_v835_summ_logits_a.py and tests/python/test_v835_summ_logits_a_9890.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run live GPU1 Shard A logit collection with flushed progress lines before/after model load and every <=20 items (<=60s
    heartbeat) during the 600 forward passes, verifying spot_check_max_abs_logit_error==0.0 and 30 archived raw .npy pairs.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking
    health_run and publish results/experiment_9890_v835_summ_logits_a.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9890), task_id ("exp9890-summ-logits-a"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"), inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model (pinned Qwen3.8-27B GGUF dict with
    inference_invoked=true, inference_weights_loaded=true, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9890), reproducibility_checksum, methodology, runner_identity,
    runner_selection ("single_gpu_leased_gpu1"), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis,
    health_run.

    - honest_verdict: complete_positive_v835_summ_logits_a or complete_disqualified_v835_summ_logits_a.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - summ_logits_a_ready_score: integer 0/1.

    - item_count (300), total_live_forwards (600), raw_npy_pair_count (30), spot_check_max_abs_logit_error (0.0), label_access_count
    (0), shard_feature_table_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9890_v835_summ_logits_a.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9891-summ-logits-b
  title: 'Exp9891: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for HaluEval/summarization Shard B
    (300:600, 600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check, explicit GPU telemetry & monotonic phase profiler)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9891_v835_summ_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9887-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9888-summ-cohort-authority
    artifact_field: summ_cohort_authority_ready_score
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
  prompt: 'CONTEXT:

    Exp9887 retained Exp9774''s qualified L_pad=512 GPU1 runtime (gpu1_fa_fp32_nographs_nb512, CUDA_VISIBLE_DEVICES=1, GGML_CUDA_DISABLE_GRAPHS=1,
    GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, 0/200 glitches, 0.0 cross-process
    drift) and Exp9888 sealed 900 unexposed HaluEval/summarization items across 3 balanced 300-item shards with evaluator
    labels unopened.

    V834 operational retro (sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a) flagged durable task-scoped
    GPU telemetry (with explicit unavailable/observed status, concurrent_model_count=1, runner_selection) and disjoint monotonic
    phase profiler spans (model_setup, forward_pass, output_persistence, validation, orchestration) on all logit-collection
    tasks.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_logits_b_9878.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9878_v834_gsmplus_logits_b.py (READ-ONLY)

    - results/experiment_9888_v835_summ_cohort_authority.json (upstream public roster reference; NEVER open evaluator_labels.json)


    TASK:

    Create ONLY new V835-owned files to collect deterministic dual-pass L_pad=512 GPU1 logits for HaluEval/summarization Shard
    B (300:600):

    - openspec/capabilities/v835-summ-logits-b-9891/spec.md

    - python/carnot/reporting/summ_logits_b_9891.py

    - scripts/experiments/experiment_9891_v835_summ_logits_b.py

    - tests/python/test_v835_summ_logits_b_9891.py

    1. Authenticate Exp9887 (v826_runtime_retained_score==1), Exp9774 runtime config, and Exp9888 public_roster.json (SHA256
    verified; NEVER open evaluator_labels.json; label_access_count=0).

    2. Acquire exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1) and run deterministic teacher-forced dual-pass forwards
    (conditional Document+Summary and unconditional Summary, memory-cleared between passes, generated_tokens=0) over all 300
    items in Shard B (300:600, 600 live forwards total), archiving 30 evenly spaced raw float32 .npy logit pairs with SHA256
    hashes and verifying bit-exact 0.0 spot-check logit error.

    3. Extract full localized contrastive energy, probability/length, tail-span, and CONCOR grounding-margin raw token statistics
    per item without accessing labels.

    4. Record explicit gpu_telemetry (with availability status, GPU1 device index, memory/utilization samples or explicit
    unavailable reason, concurrent_model_count=1, runner_selection="single_gpu_leased_gpu1") and disjoint monotonic phase_timings_s
    (model_setup, forward_pass, output_persistence, validation, orchestration).

    5. Check adversarial_verify.py --json via verifier_check (max_severity==0) and pass outside_checkout_cold_replay.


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-logits-b-9891/spec.md and implement python/carnot/reporting/summ_logits_b_9891.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9891_v835_summ_logits_b.py and tests/python/test_v835_summ_logits_b_9891.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run live GPU1 Shard B logit collection with flushed progress lines before/after model load and every <=20 items (<=60s
    heartbeat) during the 600 forward passes, verifying spot_check_max_abs_logit_error==0.0 and 30 archived raw .npy pairs.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking
    health_run and publish results/experiment_9891_v835_summ_logits_b.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9891), task_id ("exp9891-summ-logits-b"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"), inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model (pinned Qwen3.8-27B GGUF dict with
    inference_invoked=true, inference_weights_loaded=true, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9891), reproducibility_checksum, methodology, runner_identity,
    runner_selection ("single_gpu_leased_gpu1"), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis,
    health_run.

    - honest_verdict: complete_positive_v835_summ_logits_b or complete_disqualified_v835_summ_logits_b.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - summ_logits_b_ready_score: integer 0/1.

    - item_count (300), total_live_forwards (600), raw_npy_pair_count (30), spot_check_max_abs_logit_error (0.0), label_access_count
    (0), shard_feature_table_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9891_v835_summ_logits_b.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9892-summ-logits-c
  title: 'Exp9892: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits for HaluEval/summarization Shard C
    (600:900, 600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check, explicit GPU telemetry & monotonic phase profiler)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9892_v835_summ_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9887-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9888-summ-cohort-authority
    artifact_field: summ_cohort_authority_ready_score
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
  prompt: 'CONTEXT:

    Exp9887 retained Exp9774''s qualified L_pad=512 GPU1 runtime (gpu1_fa_fp32_nographs_nb512, CUDA_VISIBLE_DEVICES=1, GGML_CUDA_DISABLE_GRAPHS=1,
    GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUBLAS_WORKSPACE_CONFIG=:4096:8, flash_attn=True, 0/200 glitches, 0.0 cross-process
    drift) and Exp9888 sealed 900 unexposed HaluEval/summarization items across 3 balanced 300-item shards with evaluator
    labels unopened.

    V834 operational retro (sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a) flagged durable task-scoped
    GPU telemetry (with explicit unavailable/observed status, concurrent_model_count=1, runner_selection) and disjoint monotonic
    phase profiler spans (model_setup, forward_pass, output_persistence, validation, orchestration) on all logit-collection
    tasks.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_logits_c_9879.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9879_v834_gsmplus_logits_c.py (READ-ONLY)

    - results/experiment_9888_v835_summ_cohort_authority.json (upstream public roster reference; NEVER open evaluator_labels.json)


    TASK:

    Create ONLY new V835-owned files to collect deterministic dual-pass L_pad=512 GPU1 logits for HaluEval/summarization Shard
    C (600:900):

    - openspec/capabilities/v835-summ-logits-c-9892/spec.md

    - python/carnot/reporting/summ_logits_c_9892.py

    - scripts/experiments/experiment_9892_v835_summ_logits_c.py

    - tests/python/test_v835_summ_logits_c_9892.py

    1. Authenticate Exp9887 (v826_runtime_retained_score==1), Exp9774 runtime config, and Exp9888 public_roster.json (SHA256
    verified; NEVER open evaluator_labels.json; label_access_count=0).

    2. Acquire exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1) and run deterministic teacher-forced dual-pass forwards
    (conditional Document+Summary and unconditional Summary, memory-cleared between passes, generated_tokens=0) over all 300
    items in Shard C (600:900, 600 live forwards total), archiving 30 evenly spaced raw float32 .npy logit pairs with SHA256
    hashes and verifying bit-exact 0.0 spot-check logit error.

    3. Extract full localized contrastive energy, probability/length, tail-span, and CONCOR grounding-margin raw token statistics
    per item without accessing labels.

    4. Record explicit gpu_telemetry (with availability status, GPU1 device index, memory/utilization samples or explicit
    unavailable reason, concurrent_model_count=1, runner_selection="single_gpu_leased_gpu1") and disjoint monotonic phase_timings_s
    (model_setup, forward_pass, output_persistence, validation, orchestration).

    5. Check adversarial_verify.py --json via verifier_check (max_severity==0) and pass outside_checkout_cold_replay.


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-logits-c-9892/spec.md and implement python/carnot/reporting/summ_logits_c_9892.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9892_v835_summ_logits_c.py and tests/python/test_v835_summ_logits_c_9892.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run live GPU1 Shard C logit collection with flushed progress lines before/after model load and every <=20 items (<=60s
    heartbeat) during the 600 forward passes, verifying spot_check_max_abs_logit_error==0.0 and 30 archived raw .npy pairs.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking
    health_run and publish results/experiment_9892_v835_summ_logits_c.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9892), task_id ("exp9892-summ-logits-c"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"), inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model (pinned Qwen3.8-27B GGUF dict with
    inference_invoked=true, inference_weights_loaded=true, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9892), reproducibility_checksum, methodology, runner_identity,
    runner_selection ("single_gpu_leased_gpu1"), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis,
    health_run.

    - honest_verdict: complete_positive_v835_summ_logits_c or complete_disqualified_v835_summ_logits_c.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - summ_logits_c_ready_score: integer 0/1.

    - item_count (300), total_live_forwards (600), raw_npy_pair_count (30), spot_check_max_abs_logit_error (0.0), label_access_count
    (0), shard_feature_table_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9892_v835_summ_logits_c.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9893-summ-admission
  title: 'Exp9893: Admit all 900 unexposed HaluEval/summarization dual-pass items from Shards A/B/C (Exp9890-Exp9892), cold-recompute
    all 90 raw .npy pairs in float64 (diff<=1e-12), verify CONCOR grounding-margin & sentence-span features, enforce zero
    label access, and publish hashed static/online views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9893_v835_summ_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9888-summ-cohort-authority
    artifact_field: summ_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp9890-summ-logits-a
    artifact_field: summ_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9891-summ-logits-b
    artifact_field: summ_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9892-summ-logits-c
    artifact_field: summ_logits_c_ready_score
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

    Exp9890, Exp9891, and Exp9892 collected deterministic L_pad=512 GPU1 dual-pass logits for all 900 sealed HaluEval/summarization
    items (1,800 live forwards, 90 raw float32 .npy logit pairs).

    Exp9893 independently authenticates all three shards, recomputes every feature from all 90 raw .npy logit pairs in float64,
    checks CONCOR Contrastive Grounding Margin and sentence-span localized lift schemas, keeps evaluator labels strictly unopened,
    and seals hashed TRAIN450/CAL150/TEST300 static views and STREAM450 (15 blocks of 30) online views.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_admission_9880.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9880_v834_gsmplus_admission.py (READ-ONLY)


    TASK:

    Create ONLY new V835-owned files:

    - openspec/capabilities/v835-summ-admission-9893/spec.md

    - python/carnot/reporting/summ_admission_9893.py

    - scripts/experiments/experiment_9893_v835_summ_admission.py

    - tests/python/test_v835_summ_admission_9893.py

    1. Authenticate Exp9888 cohort authority and Exp9890-Exp9892 shard artifacts + feature tables + all 90 raw .npy pair SHA256
    hashes; enforce label_access_count=0 (NEVER open evaluator_labels.json).

    2. Independently recompute conditional/unconditional NLL, entropy, marginal energy M_t, spilled energy D_t, context-lift
    delta_M_ctx, delta_E_tok_ctx, tail-span energy, and CONCOR grounding-margin diagnostics in float64 from all 90 raw .npy
    pairs, asserting max_abs_recompute_diff <= 1e-12.

    3. Verify exact 900-item coverage (450 TRAIN450, 150 CAL150, 300 TEST300; 300 per summary-length tertile), zero NaN/Inf,
    zero duplicate document IDs, and publish hashed admitted feature views (static + STREAM450 15x30 causal blocks).

    4. Pass outside_checkout_cold_replay, AST importer check, and explicit target_model provenance (inference_invoked=false).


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-admission-9893/spec.md and implement python/carnot/reporting/summ_admission_9893.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9893_v835_summ_admission.py and tests/python/test_v835_summ_admission_9893.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Run the admission CLI with flushed progress heartbeats across the 90 raw .npy pair recomputations, verifying max_abs_recompute_diff
    <= 1e-12 and label_access_count==0.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking
    health_run and publish results/experiment_9893_v835_summ_admission.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9893), task_id ("exp9893-summ-admission"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("no_model_load_v835_summ_admission"), inference_substrate_class ("no_model_load"),
    MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false), generated_tokens (0),
    verifier_is_oracle (false), random_seed (9893), reproducibility_checksum, methodology, runner_identity, phase_timings_s,
    phase_timing_basis, health_run.

    - honest_verdict: complete_positive_v835_summ_admission or complete_disqualified_v835_summ_admission.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - summ_admission_ready_score: integer 0/1.

    - item_count (900), raw_npy_pairs_verified (90), max_abs_recompute_diff (<=1e-12), label_access_count (0), admitted_views_reference,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9893_v835_summ_admission.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9894-summ-prospective-energy
  title: 'Exp9894: Fit and seal 15 prospective calibrated HaluEval/summarization & 6-source transfer arms (GSM-Plus/PRMBench/FEVER/QA/dialogue/general
    -> summ) on TRAIN450/CAL150 with Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP (delta_primary=0.05, n_min=29)
    + CFC-PAC (2603.27403) + CiteGuard FDR (2609.15830) + e-Closure (2610.35821) + SAFER/SCoRE/SCRC'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9894_v835_summ_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9893-summ-admission
    artifact_field: summ_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9887-contract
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
  prompt: "CONTEXT:\nThis task fulfills the Energy-Based Calibrated-Decision Training Floor on unexposed HaluEval/summarization\
    \ TRAIN450/CAL150 (never accessing TEST300 labels).\nForensic audit of V834 Exp9883 isolated why Pure-CAL150 OOF-Quantile\
    \ FST-CP failed at alpha=0.10 and alpha=0.20: applying 42-way Bonferroni (delta=0.05/(14*3)=0.00119) to the single pre-registered\
    \ primary hypothesis inflated n_min from 29 to 64 at alpha=0.10 and from 14 to 31 at alpha=0.20 (failing 1/34 errors despite\
    \ 2.94% error).\nV835 fixes this directly with Primary-First Hierarchical Gatekeeping Pure-CAL150 OOF-Quantile FST-CP:\n\
    - Lane B1 (Primary-First Hierarchical FST-CP): allocates full delta_primary=0.05 strictly to the single pre-registered\
    \ primary arm localized_contrastive_energy, starting at q_start(alpha) from n_min(alpha, 0.05) = ceil(ln(0.05)/ln(1-alpha))\
    \ -> n_min=29 at alpha=0.10, 14 at alpha=0.20, 6 at alpha=0.40, using 5-fold OOF TRAIN450 temperature and OOF score quantiles\
    \ with ZERO CAL150 leakage! Secondary/control arms are reported separately at both unadjusted diagnostic delta=0.05 and\
    \ family-adjusted Bonferroni delta without shrinking the primary delta.\n- Lane B2 (CFC-PAC 2603.27403 + CiteGuard BH-FDR\
    \ 2609.15830): seals tertile-conditional acceptance thresholds via OOF quantile regression + PAC stability margin on pure\
    \ CAL150 and conformal BH-FDR thresholds for multi-sentence faithfulness.\n- Lane B3 (Marginal e-Closure 2610.35821):\
    \ explicitly separated as marginal wrong-submission risk E[1(accept and wrong)] <= alpha (distinct from conditional accepted\
    \ risk P(wrong | accept) <= alpha).\n- Lane A (Legacy comparison): SAFER Clopper-Pearson, SCoRE e-value, and Hoeffding\
    \ SCRC on CAL150.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/gsmplus_prospective_energy_9881.py (READ-ONLY\
    \ passed V834 reference)\n- scripts/experiments/experiment_9881_v834_gsmplus_prospective_energy.py (READ-ONLY)\n\nTASK:\n\
    Create ONLY new V835-owned files:\n- openspec/capabilities/v835-summ-prospective-energy-9894/spec.md\n- python/carnot/reporting/summ_prospective_energy_9894.py\n\
    - scripts/experiments/experiment_9894_v835_summ_prospective_energy.py\n- tests/python/test_v835_summ_prospective_energy_9894.py\n\
    1. Authenticate Exp9893 admitted views, Exp9888 TRAIN450/CAL150 labels ONLY (strictly zero TEST300 label access), and\
    \ all six retained frozen transfer head authorities (Exp9881 GSM-Plus, Exp9868 PRMBench, Exp9838 FEVER, Exp9825 QA, Exp9812\
    \ dialogue, Exp9799 general).\n2. Fit and seal 15 prospective calibrated arms on TRAIN450/CAL150:\n   - 8 HaluEval/summarization-trained\
    \ arms: localized_contrastive_energy (primary), probability_length_rich (fair matched control), combined_rich, kan_tsl_energy\
    \ (2503.01195 / KAEM 2506.14167), svgp_kan_energy (2512.05306), legacy_raw_energy, energy_donor, length_only.\n   - 7\
    \ zero-shot 6-source transfer arms: frozen_gsmplus_localized_transfer, frozen_prmbench_localized_transfer, frozen_fever_localized_transfer,\
    \ frozen_qa_localized_transfer, frozen_qa_combined_transfer, frozen_dialogue_localized_transfer, frozen_general_localized_transfer.\n\
    3. Seal Lane A (SAFER/SCoRE/SCRC), Lane B1 (Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP with delta_primary=0.05\
    \ -> n_min=29 at a=0.10, 14 at a=0.20, 6 at a=0.40), Lane B2 (CFC-PAC 2603.27403 + CiteGuard BH-FDR 2609.15830), and Lane\
    \ B3 (Marginal e-Closure 2610.35821) strictly before TEST300 access.\n4. Publish SHA256-sealed fitted_heads.json and full_predictions.json\
    \ (covering all 900 items) with zero TEST300 label access and pass outside_checkout_cold_replay.\n\nVALIDATION GATE POLICY\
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
    \nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n\
    2. Create openspec/capabilities/v835-summ-prospective-energy-9894/spec.md and implement python/carnot/reporting/summ_prospective_energy_9894.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Implement scripts/experiments/experiment_9894_v835_summ_prospective_energy.py\
    \ and tests/python/test_v835_summ_prospective_energy_9894.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n4. Run fitting and calibration with flushed progress heartbeats across 5-fold OOF, 15 arms, and all certification\
    \ lanes; verify zero TEST300 label access and sealed SHA256 hashes.\n5. Run all owned gating checks (100.0 percent statement\
    \ coverage, ruff, mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify --json max_severity==0,\
    \ verdict_row_consistency_lint --strict), then run bounded non-blocking health_run and publish results/experiment_9894_v835_summ_prospective_energy.json.\n\
    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale\
    \ call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so\
    \ no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed\
    \ progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication\
    \ within the 4800s hard cap.\n- Include an owned unit test explicitly asserting artifact milestone == \"2026.12.835\"\
    , exact task_id, and exact integer experiment_id BEFORE publishing the canonical deliverable JSON.\n- Record durable task-local\
    \ start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest\
    \ with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9894), task_id\
    \ (\"exp9894-summ-prospective-energy\"), milestone (\"2026.12.835\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_v835_summ_prospective_static\"), inference_substrate_class (\"no_model_load\"\
    ), MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9894), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v835_summ_prospective_static or complete_disqualified_v835_summ_prospective_static.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- summ_static_predictions_ready_score: integer 0/1.\n\
    - arm_count (15), test300_label_access_count (0), fitted_heads_reference, full_prediction_reference, primary_first_fst_cp_cal150_summary,\
    \ cfc_pac_cal150_summary, citeguard_fdr_cal150_summary, eclosure_cal150_summary, lane_a_cal150_summary, rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9894_v835_summ_prospective_energy.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9895-summ-shifted-self-learning
  title: 'Exp9895: Run grounded-to-grounded shifted FR-11 continuous self-learning (V830 HaluEval/qa prior -> HaluEval/summarization
    STREAM450, 15 blocks of 30) testing adaptive_kan_tsl_refit & adaptive_localized_energy replication, real E2E-020 exit-73
    crash recovery, and non-interfering V835 (CFC-PAC/CiteGuard-FDR/Paraphrase-UQ/DUET/Screened-HardNet++) + V834-V825 shadows'
  phase: 3
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9895_v835_summ_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9893-summ-admission
    artifact_field: summ_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9887-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9887-contract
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
  prompt: 'CONTEXT:

    In V829 (Exp9814), shifted FR-11 continuous self-learning won decisively on grounded dialogue (+7.60pp AUROC CI95 [+0.0255,
    +0.1288], +0.0242 Brier over matched online control). In V834 (Exp9883), full-vector adaptive_kan_tsl_refit beat linear
    adaptive_localized_energy (+1.39pp AUROC CI95 [+0.0054, +0.0227], +0.0087 Brier) and legacy 1D (+13.04pp) under math-to-math
    shift.

    Exp9895 tests grounded-to-grounded shifted continuous self-learning from V830''s frozen HaluEval/qa prior (Exp9825) onto
    unexposed HaluEval/summarization STREAM450 (15 causal delayed blocks of 30) with strict local helper isolation (never
    importing Exp9894), real fresh-subprocess E2E-020 exit-73 crash recovery (0.0 diff), and non-interfering V835 + V834-V825
    diagnostic shadows.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_shifted_self_learning_9882.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9882_v834_gsmplus_shifted_self_learning.py (READ-ONLY)


    TASK:

    Create ONLY new V835-owned files (NEVER import summ_prospective_energy_9894.py; own local pins/decision helpers):

    - openspec/capabilities/v835-summ-shifted-self-learning-9895/spec.md

    - python/carnot/reporting/summ_shifted_self_learning_9895.py

    - scripts/experiments/experiment_9895_v835_summ_shifted_self_learning.py

    - tests/python/test_v835_summ_shifted_self_learning_9895.py

    1. Authenticate Exp9893 STREAM450 views, Exp9888 TRAIN450/CAL150 labels ONLY (strictly zero TEST300 label access), and
    Exp9825 frozen HaluEval/qa prior heads.

    2. Run 15 causal delayed-release blocks (30 items/block = 450 items) across all 6 online arms: adaptive_localized_energy,
    adaptive_kan_tsl_refit (full-vector spline refit), adaptive_probability_length_rich (matched online control), adaptive_scale_bias,
    legacy_1d_adaptive_kan_tsl, and frozen_qa_prior.

    3. Execute real fresh-subprocess E2E-020 exit-73 crash injection at block 7 and verify bit-exact 0.0 resume diff across
    final states and sealed TEST300 predictions.

    4. Run non-interfering V835 diagnostic shadows (CFC-PAC 2603.27403, CiteGuard BH-FDR 2609.15830, Paraphrase-Aware UQ 2610.04239,
    DUET dual projection 2611.29269, Screened HardNet++ 2611.41793) plus V834-V825 shadows, asserting learner_state_hash_before
    == learner_state_hash_after (affects_predictions=false, affects_updates=false).

    5. Seal online predictions on all 300 TEST300 items (zero TEST300 label access) and emit verdict_class="null" (online
    training/sealing before audit).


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-shifted-self-learning-9895/spec.md and implement python/carnot/reporting/summ_shifted_self_learning_9895.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9895_v835_summ_shifted_self_learning.py and tests/python/test_v835_summ_shifted_self_learning_9895.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Execute causal STREAM450 learning, real E2E-020 exit-73 crash recovery, and shadow telemetry with flushed per-block
    progress lines; verify 0.0 resume diff and zero TEST300 label access.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check
    asserting zero Exp9894 import, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict),
    then run bounded non-blocking health_run and publish results/experiment_9895_v835_summ_shifted_self_learning.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9895), task_id ("exp9895-summ-shifted-self-learning"), milestone ("2026.12.835"), run_date, duration_s,
    gate_policy ("current_milestone_only_v1"), inference_substrate ("no_model_load_v835_summ_shifted_learning"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9895), reproducibility_checksum, methodology, runner_identity,
    phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_null_v835_summ_shifted_learning or complete_disqualified_v835_summ_shifted_learning.

    - verdict_class: null | disqualified | blocked | partial.

    - summ_online_predictions_ready_score: integer 0/1.

    - completed_blocks (15), test300_label_access_count (0), exit73_resume_max_abs_diff (0.0), online_prediction_reference,
    v835_shadow_summaries, v834_through_v825_shadow_summaries, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9895_v835_summ_shifted_self_learning.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9896-summ-decision-audit
  title: 'Exp9896: Authenticate Exp9894/Exp9895 seals, open Exp9888 HaluEval/summarization TEST300 labels once (N=300, 10,000
    paired bootstrap draws, seed=9888), audit GAP-ORACLE-DISTINCT, Primary-First Hierarchical FST-CP (n_min=29) + CFC-PAC
    + CiteGuard-FDR + e-Closure vs SAFER/SCoRE/SCRC, 6-source transfer, grounded shifted self-learning, length tertiles, and
    CONCOR grounding margin'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9896_v835_summ_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9893-summ-admission
    artifact_field: summ_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9894-summ-prospective-energy
    artifact_field: summ_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9895-summ-shifted-self-learning
    artifact_field: summ_online_predictions_ready_score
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
  prompt: "CONTEXT:\nExp9894 sealed all 15 static and 6-source transfer predictions and certification thresholds, and Exp9895\
    \ sealed all 6 grounded shifted self-learning predictions (V830 QA -> Summarization) strictly before TEST300 label access.\n\
    Exp9896 opens Exp9888's sealed HaluEval/summarization TEST300 labels exactly ONCE after authenticating every upstream\
    \ SHA256 seal, auditing GAP-ORACLE-DISTINCT on document-grounded summarization (zero cheap executable oracle) and directly\
    \ testing whether Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP (delta_primary=0.05, n_min=29) certifies\
    \ non-empty alpha=0.10 conditional accepted risk on TEST300.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/gsmplus_decision_audit_9883.py\
    \ (READ-ONLY passed V834 reference)\n- scripts/experiments/experiment_9883_v834_gsmplus_decision_audit.py (READ-ONLY)\n\
    \nTASK:\nCreate ONLY new V835-owned files:\n- openspec/capabilities/v835-summ-decision-audit-9896/spec.md\n- python/carnot/reporting/summ_decision_audit_9896.py\n\
    - scripts/experiments/experiment_9896_v835_summ_decision_audit.py\n- tests/python/test_v835_summ_decision_audit_9896.py\n\
    1. Authenticate Exp9888, Exp9893, Exp9894, and Exp9895 artifact and prediction seals with monotonic timestamp ordering\
    \ (authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns), then open Exp9888 TEST300 labels once (test300_label_open_count==1).\n\
    2. Run 10,000 paired bootstrap draws (seed=9888, shared draws checksum) across all 15 static/transfer arms and all 6 online\
    \ arms.\n3. Audit all pre-registered scientific scores honestly (never tuning thresholds on TEST300):\n   - independent_generalization_score\
    \ (1 iff pre-registered primary bounds pass with CI95 excluding 0 over fair probability_length_rich and controls)\n  \
    \ - prospective_energy_increment_score (1 iff localized_contrastive_energy beats fair probability_length_rich with CI95>0\
    \ on AUROC or Brier)\n   - pure_cal_primary_fst_certified_alpha01_score (1 iff Primary-First Hierarchical Pure-CAL150\
    \ OOF-Quantile FST-CP at delta_primary=0.05, n_min=29 certifies non-empty accepts at alpha=0.10 with empirical TEST300\
    \ conditional accepted error <= 0.10)\n   - shifted_learning_signal_score (1 iff adaptive_localized_energy or adaptive_kan_tsl_refit\
    \ beats both frozen_qa_prior and matched online control adaptive_probability_length_rich with CI95>0)\n4. Report complete\
    \ comparisons across: Primary-First Hierarchical FST-CP (conditional risk), CFC-PAC (2603.27403, conditional tertile coverage),\
    \ CiteGuard BH-FDR (2609.15830), marginal e-Closure (2610.35821), Lane A SAFER/SCoRE/SCRC, 6-source transfer matrix (grounded\
    \ QA/dialogue/FEVER vs math PRMBench/GSM-Plus vs general), 3 summary-length tertiles, CONCOR Contrastive Grounding Margin\
    \ diagnostic, 2606.29054 CRC feasibility, and all 300 per-unit rows.\n5. Set verdict_class=\"positive\" only if independent_generalization_score==1\
    \ or shifted_learning_signal_score==1; otherwise emit honest verdict_class=\"null\" with summ_audit_complete_score=1.\n\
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
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line\
    \ before and after reading.\n2. Create openspec/capabilities/v835-summ-decision-audit-9896/spec.md and implement python/carnot/reporting/summ_decision_audit_9896.py\
    \ in chunks of <=200 lines with flushed progress messages between tool calls.\n3. Implement scripts/experiments/experiment_9896_v835_summ_decision_audit.py\
    \ and tests/python/test_v835_summ_decision_audit_9896.py in chunks of <=200 lines with flushed progress messages between\
    \ tool calls.\n4. Run the one-shot TEST300 audit with flushed progress heartbeats during the 10,000-draw paired bootstrap;\
    \ confirm seals_authenticated_before_label_open==true and test300_label_open_count==1.\n5. Run all owned gating checks\
    \ (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check, cold replay, adversarial_verify\
    \ --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking health_run and publish\
    \ results/experiment_9896_v835_summ_decision_audit.json.\n- Emit a flushed progress line (`print(..., flush=True)`) at\
    \ EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite),\
    \ and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines\
    \ in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving\
    \ 1200s for verification and 300s for publication within the 4800s hard cap.\n- Include an owned unit test explicitly\
    \ asserting artifact milestone == \"2026.12.835\", exact task_id, and exact integer experiment_id BEFORE publishing the\
    \ canonical deliverable JSON.\n- Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s\
    \ spans (never relying on disk mtime).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff\
    \ check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the\
    \ canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed,\
    \ timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9896), task_id (\"exp9896-summ-decision-audit\"\
    ), milestone (\"2026.12.835\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v835_summ_decision_audit\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (pinned upstream GGUF provenance dict with inference_invoked=false), generated_tokens (0), verifier_is_oracle (false),\
    \ random_seed (9888), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n\
    - honest_verdict: complete_positive_v835_summ_decision_audit or complete_null_v835_summ_decision_audit or complete_disqualified_v835_summ_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- summ_audit_complete_score: integer 0/1.\n- independent_generalization_score:\
    \ integer 0/1.\n- prospective_energy_increment_score: integer 0/1.\n- pure_cal_primary_fst_certified_alpha01_score: integer\
    \ 0/1.\n- shifted_learning_signal_score: integer 0/1.\n- seals_authenticated_before_label_open (true), test300_label_open_count\
    \ (1), test_sample_size (300), bootstrap_draws (10000), static_arm_metrics, transfer_6source_metrics, paired_bootstrap_contrasts,\
    \ online_arm_metrics, online_bootstrap_contrasts, pure_cal150_primary_first_fst_cp_test300, pure_cal150_cfc_pac_test300,\
    \ pure_cal150_citeguard_fdr_test300, pure_cal150_eclosure_test300, lane_a_certification_test300, length_tertile_slices,\
    \ concor_grounding_margin_diagnostic, crc_feasibility_2606_29054, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9896_v835_summ_decision_audit.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9897-summ-complete-cost
  title: 'Exp9897: Benchmark native flash_attn=True L_pad=512 complete-service cost on HaluEval/summarization across 3 fresh
    GPU1 processes (100 sealed TEST300 items, 0.0 drift, 100 percent native-head parity, persistent-model vs cold-load amortization
    per V834 retro, full GPU telemetry & monotonic phase spans), measure V835 CFC-PAC/CiteGuard/Paraphrase-UQ/DUET/Primary-First
    FST-CP overhead, and map 2026 HW/Rust leads'
  phase: 4
  track: efficiency
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9897_v835_summ_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9887-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9894-summ-prospective-energy
    artifact_field: summ_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9895-summ-shifted-self-learning
    artifact_field: summ_online_predictions_ready_score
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

    V834 Exp9884 proved 0.0 cross-process drift, 100 percent native parity, and 2.94x frozen-LLM Amdahl ceiling on GSM-Plus.
    The V834 operational retro (sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a) recommended measuring
    cold model load vs persistent-model steady-state amortization alongside durable task-scoped GPU telemetry and disjoint
    monotonic phase spans.

    Exp9897 benchmarks complete end-to-end service cost on the first 100 sealed HaluEval/summarization TEST300 items across
    3 fresh GPU1 processes (600 live forwards, zero generated tokens, zero TEST300 label access), quantifies cold-load vs
    persistent-model amortization while preserving bit-exact deterministic dual-pass outputs, measures V835 controller/certification
    overhead, and maps 2026 external hardware/Rust leads.


    EXISTING CODE TO READ FIRST:

    - python/carnot/reporting/gsmplus_complete_cost_9884.py (READ-ONLY passed V834 reference)

    - scripts/experiments/experiment_9884_v834_gsmplus_complete_cost.py (READ-ONLY)


    TASK:

    Create ONLY new V835-owned files:

    - openspec/capabilities/v835-summ-complete-cost-9897/spec.md

    - python/carnot/reporting/summ_complete_cost_9897.py

    - scripts/experiments/experiment_9897_v835_summ_complete_cost.py

    - tests/python/test_v835_summ_complete_cost_9897.py

    1. Authenticate Exp9774 runtime, Exp9894 sealed 15-head artifact, and Exp9895 online artifact; enforce test300_label_access_count=0
    (NEVER open evaluator_labels.json).

    2. Run 3 fresh sequential GPU1 processes (exclusive GpuLease, CUDA_VISIBLE_DEVICES=1, gpu1_fa_fp32_nographs_nb512, generated_tokens=0)
    over the first 100 sealed HaluEval/summarization TEST300 items (200 forwards/proc = 600 live forwards), asserting 0.0
    cross-process probability drift and 100.0 percent native decision parity across all 15 heads and all calibration lanes.

    3. Explicitly decompose cold_model_load_timings_s vs per-item persistent-model steady-state forward latency and compute
    multi-shard persistent-model reuse savings projection (reported measurement only; never a pass/fail latency gate) plus
    Amdahl ceiling summary.

    4. Measure V835 guard/adaptation overhead (CFC-PAC, CiteGuard BH-FDR, Paraphrase-UQ, DUET, Screened HardNet++, Primary-First
    Hierarchical FST-CP, e-Closure) and record durable gpu_telemetry (with explicit observed/unavailable status), concurrent_model_count=1,
    runner_selection="single_gpu_leased_gpu1", and disjoint monotonic phase_timings_s.

    5. Record external_hardware_operation_map covering 2026 external leads (2611.11543 distributed digital Ising cost models
    up to 1M spins, 2603.03719 stochastic Ising NQS, 2611.41793 Screened HardNet++, dcharlot-physicalai-bmi/efa Rust/WebGPU
    EBM, dcharlot-physicalai-bmi/ferrotherm, AndresCdo/kan-rust, VlaDexa/burn-efficient-kan, srigas/jaxKAN, Extropic Z1/THRML,
    Logical Intelligence Kona/Aleph) with local_speedup_claim=false on every entry.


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-complete-cost-9897/spec.md and implement python/carnot/reporting/summ_complete_cost_9897.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Implement scripts/experiments/experiment_9897_v835_summ_complete_cost.py and tests/python/test_v835_summ_complete_cost_9897.py
    in chunks of <=200 lines with flushed progress messages between tool calls.

    4. Execute the 3 fresh GPU1 service-cost processes with flushed progress lines before/after each process load and every
    <=20 items; verify 0.0 drift and 100.0 percent parity.

    5. Run all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check,
    cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking
    health_run and publish results/experiment_9897_v835_summ_complete_cost.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9897), task_id ("exp9897-summ-complete-cost"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("live_gpu1_llama_cpp_qwen38_27b_pad512_no_generation"), inference_substrate_class
    ("model_load_no_generation"), MODEL_SPECS (["unsloth/Qwen3.8-27B-GGUF"]), target_model (pinned Qwen3.8-27B GGUF dict with
    inference_invoked=true, inference_weights_loaded=true, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9897), reproducibility_checksum, methodology, runner_identity,
    runner_selection ("single_gpu_leased_gpu1"), concurrent_model_count (1), gpu_telemetry, phase_timings_s, phase_timing_basis,
    health_run.

    - honest_verdict: complete_positive_v835_summ_complete_cost or complete_disqualified_v835_summ_complete_cost.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - service_cost_ready_score: integer 0/1.

    - adaptation_cost_ready_score: integer 0/1.

    - cost_inventory_ready_score: integer 0/1.

    - process_count (3), total_live_forwards (600), max_cross_process_prob_diff (0.0), native_decision_parity_rate (1.0),
    test300_label_access_count (0), cold_model_load_timings_s, persistent_model_amortization_summary, amdahl_ceiling_summary,
    adaptation_guard_overhead, external_hardware_operation_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9897_v835_summ_complete_cost.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9898-summ-rust-parity
  title: 'Exp9898: Implement TAUTOLOGY-clean zero-unsafe pure-Rust HaluEval/summarization calibrated energy-head, KAN-TSL,
    6-source transfer, Primary-First Hierarchical FST-CP (n_min=29), CFC-PAC, CiteGuard-FDR, e-Closure, SAFER, SCoRE, and
    SCRC scorer in crates/carnot-core/src/bin/contrastive_energy_9898.rs proving <=1e-12 float64 parity across all 900 items'
  phase: 4
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9898_v835_summ_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9893-summ-admission
    artifact_field: summ_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9894-summ-prospective-energy
    artifact_field: summ_static_predictions_ready_score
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

    In V834, Exp9885 achieved TAUTOLOGY-clean zero-unsafe pure-Rust parity on all 900 GSM-Plus items (max_abs_prob_diff_all_heads=6.66e-16,
    15.96x descriptive batch speedup, 0 unsafe blocks, zero adversarial warnings).

    Exp9898 implements the standalone zero-unsafe pure-Rust scorer for all 900 admitted HaluEval/summarization items across
    all 15 heads (8 summarization + 7 zero-shot 6-source transfer) and every V835 certification lane (Primary-First Hierarchical
    FST-CP, CFC-PAC, CiteGuard-FDR, e-Closure, SAFER, SCoRE, SCRC), proving <=1e-12 float64 parity and 100 percent decision
    agreement against Python (FR-05, FR-08, NFR-01, NFR-02).


    EXISTING CODE TO READ FIRST:

    - crates/carnot-core/src/bin/contrastive_energy_9885.rs (READ-ONLY passed V834 Rust reference)

    - python/carnot/reporting/gsmplus_rust_parity_9885.py (READ-ONLY passed V834 Python wrapper)

    - scripts/experiments/experiment_9885_v834_gsmplus_rust_parity.py (READ-ONLY)


    TASK:

    Create ONLY new V835-owned files:

    - openspec/capabilities/v835-summ-rust-parity-9898/spec.md

    - crates/carnot-core/src/bin/contrastive_energy_9898.rs

    - python/carnot/reporting/summ_rust_parity_9898.py

    - scripts/experiments/experiment_9898_v835_summ_rust_parity.py

    - tests/python/test_v835_summ_rust_parity_9898.py

    1. Implement zero-unsafe (#![forbid(unsafe_code)]) pure-Rust binary crates/carnot-core/src/bin/contrastive_energy_9898.rs
    scoring all 900 admitted HaluEval/summarization items across all 15 heads (linear, KAN-TSL, SVGP-KAN, 6-source transfer)
    and all certification thresholds (Primary-First Hierarchical FST-CP, CFC-PAC, CiteGuard-FDR, e-Closure, SAFER, SCoRE,
    SCRC) with zero label access.

    2. Verify cargo build --release --bin contrastive_energy_9898, cargo test --bin contrastive_energy_9898, cargo clippy
    -p carnot-core --bin contrastive_energy_9898 -- -D warnings, and cargo fmt --check on the new file.

    3. Prove max_abs_prob_diff_all_heads <= 1e-12 and 100.0 percent decision agreement across all 900 items and all 15 heads
    vs Exp9894''s sealed Python predictions. Prevent TAUTOLOGY flags by emitting ONE top-level max_abs_prob_diff_all_heads
    float and placing all per-head / per-lane breakdowns strictly inside nested parity_breakdown.

    4. Report python_batch_ms, rust_batch_ms, and observed_speedup_ratio as descriptive measurements only (never asserted
    in pass/fail tests under current_milestone_only_v1).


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

    1. Read the EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.

    2. Create openspec/capabilities/v835-summ-rust-parity-9898/spec.md and implement crates/carnot-core/src/bin/contrastive_energy_9898.rs
    in chunks of <=200 lines with flushed progress messages between tool calls.

    3. Build, test, and clippy-check the Rust binary with flushed progress lines before and after each cargo call.

    4. Implement python/carnot/reporting/summ_rust_parity_9898.py, scripts/experiments/experiment_9898_v835_summ_rust_parity.py,
    and tests/python/test_v835_summ_rust_parity_9898.py in chunks of <=200 lines with flushed progress messages between tool
    calls.

    5. Run the parity CLI, all owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage,
    AST importer check, cold replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then
    run bounded non-blocking health_run and publish results/experiment_9898_v835_summ_rust_parity.json.

    - Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale
    call (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no
    silence gap ever approaches 600s.

    - Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.

    - Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.

    - Include an owned unit test explicitly asserting artifact milestone == "2026.12.835", exact task_id, and exact integer
    experiment_id BEFORE publishing the canonical deliverable JSON.

    - Record durable task-local start/end timestamps and disjoint monotonic phase_timings_s spans (never relying on disk mtime).

    - Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict,
    scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py --json (verifier_check max_severity==0),
    and scripts/verdict_row_consistency_lint.py --strict BEFORE publishing the canonical deliverable JSON.

    - Run a time-limited post-gate health_run (affects_gate=false) recording ran, passed, failed, timeouts, and wall_time_s.


    REQUIRED ARTIFACT FIELDS:

    - experiment_id (9898), task_id ("exp9898-summ-rust-parity"), milestone ("2026.12.835"), run_date, duration_s, gate_policy
    ("current_milestone_only_v1"), inference_substrate ("no_model_load_v835_summ_rust_parity"), inference_substrate_class
    ("no_model_load"), MODEL_SPECS ([]), target_model (pinned upstream GGUF provenance dict with inference_invoked=false),
    generated_tokens (0), verifier_is_oracle (false), random_seed (9898), reproducibility_checksum, methodology, runner_identity,
    phase_timings_s, phase_timing_basis, health_run.

    - honest_verdict: complete_positive_v835_summ_rust_parity or complete_disqualified_v835_summ_rust_parity.

    - verdict_class: positive | disqualified | blocked | null | partial.

    - summ_rust_parity_ready_score: integer 0/1.

    - item_count (900), head_count (15), label_access_count (0), rust_unsafe_blocks_count (0), cargo_clippy_passed (true),
    cargo_test_passed (true), max_abs_prob_diff_all_heads (<=1e-12), parity_breakdown, python_batch_ms, rust_batch_ms, observed_speedup_ratio,
    rows, per_unit_rows, owned_statement_coverage, gate_check_summary.


    Run: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9898_v835_summ_rust_parity.py
    --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py.'
- id: exp9899-capstone
  title: 'Exp9899: Unconditionally reconcile all 13 V835 outcomes (Exp9887-Exp9899), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V834 lineage read-only, profile reconciliation phase spans & cached manifest parsing, explicitly
    assert milestone==2026.12.835 & task_id identity on every row, and freeze honest continuation boundaries for V836 under
    current_milestone_only_v1'
  phase: 4
  track: reporting
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.835
  deliverable: results/experiment_9899_v835_capstone.json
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
  prompt: "CONTEXT:\nExp9899 is the unconditional capstone reconciliation for milestone 2026.12.835 (Exp9887-Exp9899). It\
    \ has NO upstream gated_on block so it always runs and faithfully records every passed, null, blocked, or disqualified\
    \ V835 outcome.\nNever emit verdict_class=\"partial\" for external upstream nulls/blocks \u2014 emit verdict_class=\"\
    positive\" when reconciliation itself passes cleanly (reconciliation_ready_score=1), or \"blocked\" if external reconciliation\
    \ inputs are missing.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v834_capstone.py (READ-ONLY passed V834\
    \ reference)\n- scripts/experiments/experiment_9886_v834_capstone.py (READ-ONLY)\n- openspec/change-proposals/v834-capstone-inputs.json\
    \ (READ-ONLY)\n\nTASK:\nCreate ONLY new V835-owned files (NEVER modify historical_contract_inputs.py or any pre-existing\
    \ module):\n- openspec/capabilities/v835-capstone-9899/spec.md\n- openspec/change-proposals/v835-capstone-inputs.json\n\
    - python/carnot/reporting/v835_capstone.py\n- scripts/experiments/experiment_9899_v835_capstone.py\n- tests/python/test_v835_capstone_9899.py\n\
    1. Authenticate all 13 V835 outcomes (Exp9887-Exp9899), explicitly asserting milestone==\"2026.12.835\", exact task_id,\
    \ and exact integer experiment_id on every outcome row (flagging any mismatch in identity_issues).\n2. Recompute stable\
    \ G1-G4 via scripts/publication_gate.py --json and record publication_gate_snapshot and unmet_gates (never deprecated\
    \ publication_blocker_count).\n3. Preserve V789-V834 lineage read-only with rollover-safe preserved-archive authentication\
    \ inside openspec/change-proposals/v835-capstone-inputs.json.\n4. Record disjoint monotonic phase_timings_s (launch, input_load,\
    \ validation, compute, publication) and cached_manifest_profile, keep primary JSON strictly <10 MB via hashed sidecars,\
    \ keep private-output scratch beside explicit --output paths, and freeze honest continuation_decisions for V836 (never\
    \ retrying an honest null as a win).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any\
    \ conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read the EXISTING\
    \ CODE TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create openspec/capabilities/v835-capstone-9899/spec.md\
    \ and openspec/change-proposals/v835-capstone-inputs.json; print a flushed progress line.\n3. Implement python/carnot/reporting/v835_capstone.py,\
    \ scripts/experiments/experiment_9899_v835_capstone.py, and tests/python/test_v835_capstone_9899.py in chunks of <=200\
    \ lines with flushed progress messages between tool calls.\n4. Run the capstone CLI with flushed progress lines, verifying\
    \ all 13 outcome_rows, publication_gate.py --json, <10 MB primary JSON, and rollover-safe archive checks.\n5. Run all\
    \ owned gating checks (100.0 percent statement coverage, ruff, mypy --strict, spec coverage, AST importer check, cold\
    \ replay, adversarial_verify --json max_severity==0, verdict_row_consistency_lint --strict), then run bounded non-blocking\
    \ health_run and publish results/experiment_9899_v835_capstone.json.\n- Emit a flushed progress line (`print(..., flush=True)`)\
    \ at EVERY phase boundary, before and after every minute-scale call (model load, inference, subprocess, benchmark, test\
    \ suite), and inside long loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over\
    \ 200 lines in chunks of at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by\
    \ 3300s, reserving 1200s for verification and 300s for publication within the 4800s hard cap.\n- Include an owned unit\
    \ test explicitly asserting artifact milestone == \"2026.12.835\", exact task_id, and exact integer experiment_id BEFORE\
    \ publishing the canonical deliverable JSON.\n- Record durable task-local start/end timestamps and disjoint monotonic\
    \ phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with 100.0 percent statement coverage (zero\
    \ exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay,\
    \ scripts/adversarial_verify.py --json (verifier_check max_severity==0), and scripts/verdict_row_consistency_lint.py --strict\
    \ BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9899), task_id (\"exp9899-capstone\"\
    ), milestone (\"2026.12.835\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v835_capstone\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"\
    not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9899), reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, cached_manifest_profile, health_run.\n- honest_verdict:\
    \ complete_positive_v835_reconciliation or complete_disqualified_v835_reconciliation.\n- verdict_class: positive | disqualified\
    \ | blocked | null (NEVER partial for external upstream blocks/nulls).\n- reconciliation_ready_score: integer 0/1.\n-\
    \ outcome_rows (all 13 Exp9887-Exp9899 rows), publication_gate_snapshot, unmet_gates, current_science_paper_ready, summ_cohort_and_shards_summary,\
    \ summ_science_summary, shifted_learning_summary, summ_cost_summary, summ_rust_parity_summary, victris_summary, continuation_decisions,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9899_v835_capstone.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
