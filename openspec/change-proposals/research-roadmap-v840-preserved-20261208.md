# Carnot Research Roadmap v840: V839 Retained Runtime, Unopened MMLU-Pro 8-Domain Cohort Authority (Exp9940), & 10-Source Transfer Heads (NLI-FEVER+Tool-Output+README+Summ+GSM-Plus+PRMBench+FEVER+QA+Dialogue+General), Unified Verifier-Check Predicate Fixing V839 Info-Flag Disqualification (Exp9942-Exp9944) Across Clean 3-Shard L_pad=512 GPU1 MMLU-Pro Logits (Semantic Energy 2508.14496, Spilled Energy 2602.18671, CORTEX Residuals, Free-Energy Dispersion 2606.19404) & <=1e-12 Cross-Run Parity, 900-Item Admission & Sealed TEST300 Expert-Domain GAP-ORACLE-DISTINCT + 10-Source Transfer + Pure-CAL240 FST-CP (with Multi-Alpha Monotonicity)/8-Domain HG-CRC/DS-CP/CSA/CLIFT/e-Closure + TOUCKAN Audit, Cross-Domain Reasoning-vs-Factual Shifted Self-Learning (PRMBench vs NLI-FEVER -> MMLU-Pro, KAN-CL + Corrupted-Feedback OCP Shadow), Qualified Native Service Cost (Shared-Prep A/B + GPU Telemetry) & Zero-Unsafe 21-Head Pure-Rust Parity, 11-Benchmark Cross-Domain Regime Law Meta-Synthesis (V828-V840, N=3,200 Sealed TEST Items, Mycelium Stratification), and Victris v41

**Milestone:** 2026.12.840
**Created:** 2026-12-08 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.839, complete (`experiments_completed=7` in `results/operational_retro_2026_12_839.json`, `sha256:eac0cc064d8f7e34a8464e0355b848906178c8039ddd5249f13f9cbbbad336b6`, `48.6 min` total). `Exp9939` contract (`contract_ready_score=1`), `Exp9940` `TIGER-Lab/MMLU-Pro` 8-domain 900-item cohort authority (`mmlupro_cohort_authority_ready_score=1`, `answer_len_auroc=0.4872`, `question_len_auroc=0.4988`, `cold_replay` passed, `TEST300` labels strictly unopened), `Exp9941` Victris `v40_exp9941` (`victris_v40_ready_score=1`, offline `null`, external 1000 ms reply budget passed), and `Exp9951` capstone (`reconciliation_ready_score=1`, G1–G4 all `true`, `unmet_gates=[]`, `identity_issues=[]`) all passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit proved all three MMLU-Pro GPU1 shard collectors (`Exp9942`, `Exp9943`, `Exp9944`) finished 100 percent of their scientific work (`300` items, `600` live forwards, `30` raw `.npy` pairs, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, `100.0%` owned coverage, `cold_replay` passed, `9/10` gates passed) and disqualified solely on `verifier_check` because V839 required `exit_code==0 and flagged_count==0`, whereas deterministic `spot_check_max_abs_logit_error=0.0` emits one `severity="info"` notice (`max_severity=0, warning_count=0, critical_count=0, exit_code=1`). `Exp9945`–`Exp9950` pre-gate blocked cleanly with zero wasted compute, preserving `Exp9940`'s unopened `TEST300` vault. V840 retains passed `Exp9940` directly, fixes `verifier_check` mechanically across all 13 tasks with unit tests on all four severity branches, cleanly completes `MMLU-Pro` through pure-Rust parity, and uses the freed 13th slot for an 11-benchmark cross-domain regime synthesis (`Exp9963`).
**Execution contract:** Exactly **13 tasks, Exp9952 through Exp9964**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V839 preserved queue](research-roadmap-v839-queue-preserved-20261208.yaml) (`sha256:7c3af113cccf14b82098c4311cda8e8d4c43e06e7cacaf74e92d9eb0191f8b58`) and [V839 preserved design](research-roadmap-v839-preserved-20261208.md) (`sha256:a5bfb555197ef3a0764a6eacfbb3918d9f4c9dbf9ce2e4b9457a1a01c79aa902`) are saved byte for byte alongside `openspec/change-proposals/v839-contract-inputs.json` (`sha256:63f137305851a9ac16b5560731c51657462c93d7383f4ffa1a3c36143bc9bd5e`), `openspec/change-proposals/v839-capstone-inputs.json` (`sha256:7054275eef5cba5c177d7d56bb28e65459c722556f8c39f96c4ca9b237dc2ec7`), `results/operational_retro_2026_12_839.json` (`sha256:eac0cc064d8f7e34a8464e0355b848906178c8039ddd5249f13f9cbbbad336b6`), and all V839 artifacts (`Exp9939`–`Exp9951`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V839 proved and why V840 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V839 Contract (`Exp9939`), MMLU-Pro Cohort Authority (`Exp9940`), Victris `v40_exp9941` (`Exp9941`), Capstone (`Exp9951`) | **4 OF 4 NON-SHARD TASKS PASSED (`48.6 min`, zero identity issues):** `Exp9940` sealed 900 untouched unique-`question_id` items across 8 non-executable `TIGER-Lab/MMLU-Pro` domains (`answer_len_auroc=0.4872`, `question_len_auroc=0.4988`, `cold_replay` passed, `TEST300` strictly unopened); `Exp9941` qualified `CLIFT`/CRC-routing/filtration/`TOUCKAN` offline within the external 1000 ms reply budget; `Exp9951` confirmed G1–G4 all `true` and `identity_issues=[]`. | `Exp9945`–`Exp9950` pre-gate blocked behind `Exp9942`–`Exp9944`, so expert-domain `MMLU-Pro` `GAP-ORACLE-DISTINCT`, 10-source transfer, shifted self-learning, native service cost, and pure-Rust parity remain unmeasured. |
| MMLU-Pro GPU1 Shards (`Exp9942`, `Exp9943`, `Exp9944`) | **100% SCIENTIFIC WORK CLEAN; SINGLE PREDICATE BUG ISOLATED:** Every shard ran 600 live GPU1 forwards, wrote 30 raw `.npy` pairs and full token traces, verified `spot_check_max_abs_logit_error=0.0` and `label_access_count=0`, and passed 9/10 gates (`ast_importers`, `owned_pytest`, `ruff`, `format`, `mypy`, `spec`, `owned_statement_coverage`, `cold_replay`, `row_lint`). Disqualified solely because `exit_code==0 and flagged_count==0` rejected `adversarial_verify.py`'s single `severity="info"` note (`max_severity=0, warning_count=0, critical_count=0, exit_code=1`). | Disqualified shards are never retained as passed authorities. V840 `Exp9954`–`Exp9956` re-collect all three shards cleanly under the unified `verifier_check` predicate (accepting both clean `-1` and info-only `0`, failing closed on warning/critical) and verify `<=1e-12` cross-run parity against diagnostic `Exp9942`–`Exp9944`. |
| Multi-Benchmark Corpus (`V828`–`V838`, 10 Completed Audits) | **10 SEALED BENCHMARKS COMPLETE ON ONE FROZEN RUNTIME (`Exp9774`):** `HaluEval/summarization` (`Exp9896`) delivered Carnot's first complete oracle-distinct north-star win (`+13.62pp` AUROC, `+0.0582` Brier, online `+21.58pp`); `HaluEval/dialogue` (`Exp9814`) won shifted self-learning (`+7.60pp`); `PRMBench` (`Exp9870`) won Brier (`+0.0191`); `README` (`Exp9909`) certified `Pure-CAL240` `alpha=0.10` `FST-CP`; short claims (`nli_fever`, `Exp9935`) stayed honest null (`-1.38pp`). | No unified, SHA256-authenticated meta-synthesis yet quantifies the pooled random-effects energy increment and regime law across all 11 benchmarks (`V828`–`V840`, `N=3,200` sealed `TEST` items). V840 `Exp9963` fills this gap cleanly. |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Execute Sealed 8-Domain Non-Executable Expert-Domain `TIGER-Lab/MMLU-Pro` Verification Under Fixed Unified `verifier_check` + 11-Benchmark Cross-Domain Regime Law Meta-Synthesis):** Retained `Exp9940` holds 900 untouched, length-matched expert items across 8 non-executable domains (`law`, `economics`, `health`, `psychology`, `biology`, `history`, `philosophy`, `business`; `verifier_is_oracle=false`; `TEST300` strictly unopened). `Exp9954`–`Exp9957` re-collect and admit all 900 items cleanly under the unified `verifier_check` predicate (`warning_count==0 and critical_count==0 and max_severity<=0`, verifying `<=1e-12` cross-run parity vs diagnostic `Exp9942`–`Exp9944`), capturing Semantic Energy (`2508.14496`), Spilled Energy (`2602.18671`), CORTEX contextual-residual smoothing, and free-energy dispersion (`2606.19404`). `Exp9958` and `Exp9960` audit `GAP-ORACLE-DISTINCT`, symmetric `semantic_residual_energy` vs `semantic_residual_prob_control`, `touckan_energy` (`2610.29909`) vs `kan_tsl_energy`, 10-source transfer (`PRMBench` reasoning vs `NLI-FEVER` factual), and `Pure-CAL240` `FST-CP` (with May 2026 Multi-Alpha Monotonicity nesting check) / 8-domain `HG-CRC` / `DS-CP` / `CSA` / `CLIFT` / `e-Closure`. `Exp9963` then synthesizes ALL 11 sealed benchmarks (`V828`–`V840`, `N=3,200` `TEST` items) with DerSimonian-Laird random-effects meta-analysis, `Mycelium` provenance/typology stratification, leave-one-benchmark-out sensitivity, and an 11-regime transfer matrix.
2. **FR-06 / FR-11 (Cross-Domain Shifted Continuous Self-Learning `PRMBench` vs `NLI-FEVER -> MMLU-Pro` + Victris `v41_exp9953`):** `Exp9953` advances Victris to `v41_exp9953` with Online Monotone Multi-Alpha Conformal Prediction (May 2026), Corrupted-Feedback OCP Guard (Wang et al., May 2026), Paraphrase-Aware Conformal Scoring Stability (Xin et al., Oct 2026), Differentiable Coherent Factuality (`DCF`, OpenReview 2026), and 41-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9959` runs TAUTOLOGY-clean delayed-block FR-11 self-learning across `MMLU-Pro` `STREAM360` (`V833 PRMBench` reasoning vs `V838 NLI-FEVER` factual warm-start) with `KAN-CL` (`2605.12306`), Corrupted-Feedback OCP diagnostic shadow, real E2E-020 exit-73 recovery (`0.0` diff), and V840 + V839–V825 shadows.
3. **FR-05 / FR-08 / NFR-01 / NFR-02 (Qualified Native Service Cost Fixing Both V838 `Exp9936` & V839 `Exp9942`–`Exp9944` Predicates + Zero-Unsafe 21-Head Pure-Rust Parity):** `Exp9961` qualifies 3 fresh GPU1 processes on the first 100 sealed `MMLU-Pro` `TEST300` items (`0.0` drift, `100%` parity, controlled shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, runner-entry monotonic phase spans, unified `verifier_check` predicate) and maps 2026 external hardware/Rust leads (`Duchstf/KANELE` FPGA'26 Best Paper on Zynq UltraScale+ MPSoC, `2512.18921`, `2509.05937`, 1M p-bit multi-FPGA DSIM, parallel inertia Ising, p-dits/p-ints, `wwillchen/ebr`, `srigas/jaxKAN`, `VlaDexa/burn-efficient-kan`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph`; zero local speedup claims). `Exp9962` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9962.rs`, `<=1e-12` across 900 items, 21 item heads, and all `Pure-CAL240` lanes, `0` unsafe). `Exp9964` unconditionally reconciles all 13 outcomes (`milestone == "2026.12.840"`).

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V840. Generator weights stay frozen.

## Research recorded before experiment design

The V840 scan in [research-references.md](../../research-references.md) checks all primary arXiv topics and all six secondary channels on 2026-12-08 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Online Conformal Prediction: Enforcing Monotonicity via Online Optimization* (arXiv May 2026) | Active multi-alpha nested OCP controller in `Exp9953` (`v41_exp9953`) and `alpha=0.10/0.20/0.40` nesting check in `Exp9958`/`Exp9960` | Diagnostic nesting verification in `Exp9958`/`Exp9960`; never alters confirmatory Primary-First `FST-CP` |
| *Online Conformal Prediction with Corrupted Feedback* (Wang, Zecchin, Simeone, arXiv May 2026) & *Paraphrase-Aware Conformal Scoring* (Xin et al., Oct 2026) | Active controllers in `Exp9953` (`v41_exp9953`) and non-interfering diagnostic shadow in `Exp9959` | External 1000 ms reply gate only in `Exp9953`; zero hidden-state or generator weight hooks |
| *Differentiable Coherent Factuality (`DCF`)* (OpenReview 2026), *Semantic Energy* (`2508.14496`), *Spilled Energy* (`2602.18671`), *CORTEX*, *Thermodynamic Signatures* (`2606.19404`), & *TOUCKANs* (`2610.29909`) | `DCF` controller in `Exp9953`; frozen dual-pass energy/residual features and finite-degree polynomial `touckan_energy` in `Exp9954`–`Exp9960` and `Exp9962` | Frozen dual-pass logits only (`generated_tokens=0`); zero hidden-state or attention-Laplacian hooks |
| *Mycelium: Meta-Study of Hallucination Detection Across Provenance, Typology, and Granularities* (HF Papers 2026), *EBT Reading Difficulty* (EMNLP 2026), & *Specification-Guided Generation* (`2610.41511`) / *Semantic Gap* (`2609.23742`) | Anchors `Exp9963` 11-benchmark provenance/typology stratification and oracle-distinct regime synthesis | Pure secondary meta-analysis over 11 SHA256-authenticated sealed audits; zero re-fitting or cherry-picking |
| *KANELÉ* (FPGA'26 Best Paper, `Duchstf/KANELE`, `2512.12850`), *Division-Free FPGA KAN* (`2512.18921`), *1M p-bit DSIM*, *Parallel Inertia Ising*, *p-dits/p-ints*, `wwillchen/ebr` (`2611.08977`), `srigas/jaxKAN`, `VlaDexa/burn-efficient-kan`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph` | External hardware/solver operation map in `Exp9961`; zero-unsafe pure-Rust production parity in `Exp9962` | External leads only; zero local FPGA, ASIC, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 12 passed assets: Exp9774 L_pad=512 GPU1 runtime, Exp9940 unopened MMLU-Pro 8-domain cohort authority, 10 passed transfer head authorities (Exp9933 NLI-FEVER through Exp9799 general), and Exp9951 V839 lineage"]
  P["Validation Gate Policy (current_milestone_only_v1) + Unified verifier_check (clean -1 & info-only 0; fail-closed warn/crit) + Semantic/Spilled/CORTEX/TOUCKAN + Multi-Alpha Monotone & Corrupted-Feedback OCP + 11-Benchmark Mycelium Regime Synthesis"]
  C["Exp9952: V840 13-task contract, V780-V839 isolation, read-only historical_contract_inputs.py, retain 12 passed upstream assets"]
  V["Exp9953: Victris v41 Online Monotone Multi-Alpha OCP, Corrupted-Feedback OCP, Paraphrase Stability, DCF, 41-Gen Conformal Elo"]
  SA["Exp9954: MMLU-Pro Shard A (0:300, 600 GPU1 fwds, unified verifier_check, <=1e-12 parity vs Exp9942)"]
  SB["Exp9955: MMLU-Pro Shard B (300:600, 600 GPU1 fwds, unified verifier_check, <=1e-12 parity vs Exp9943)"]
  SC["Exp9956: MMLU-Pro Shard C (600:900, 600 GPU1 fwds, unified verifier_check, <=1e-12 parity vs Exp9944)"]
  M["Exp9957: Clean 900-item MMLU-Pro admission + 90-pair float64 cold recompute (<=1e-12) + symmetric Semantic-Residual features"]
  S["Exp9958: MMLU-Pro 21 prospective static & 10-source transfer heads (incl. TOUCKAN) + Pure-CAL240 FST-CP/Monotone/HG-CRC/DS-CP/CSA/CLIFT/e-Closure"]
  L["Exp9959: TAUTOLOGY-clean cross-domain FR-11 self-learning (PRMBench vs NLI-FEVER -> MMLU-Pro STREAM360, KAN-CL, Corrupted-OCP shadow, E2E-020)"]
  E["Exp9960: One-shot sealed MMLU-Pro TEST300 audit (N=300, 10k bootstrap, seed=9940, Expert GAP-ORACLE-DISTINCT + 8-Domain + 10-Source Transfer)"]
  K["Exp9961: Qualified native flash_attn=True L_pad=512 MMLU-Pro complete-service cost (3 GPU1 procs, 0.0 drift, shared-prep A/B, GPU telemetry) + HW/Rust map"]
  R["Exp9962: TAUTOLOGY-clean zero-unsafe pure-Rust 21-head + Pure-CAL240 parity (<=1e-12 on 900 items, 0 unsafe)"]
  X["Exp9963: 11-Benchmark Cross-Domain Regime Law Meta-Synthesis (V828-V840, N=3,200 sealed TEST items, DerSimonian-Laird + Mycelium stratification)"]
  Z["Exp9964: Unconditional 13-outcome V840 capstone reconciliation (milestone==2026.12.840, G1-G4, V789-V839 lineage, V841 continuation boundaries)"]
  P --> C
  O --> C
  C --> SA
  C --> SB
  C --> SC
  C --> M
  SA --> M
  SB --> M
  SC --> M
  M --> S --> E
  M --> L --> E
  C -. "static & 10-source transfer authorities" .-> S
  C -. "online & PRMBench/NLI-FEVER authorities" .-> L
  C --> K
  S --> K
  L --> K
  M --> R
  S --> R
  C --> X
  E --> X
  E --> Z
  K --> Z
  R --> Z
  X --> Z
  V --> Z
  C --> Z
```

Labels stay strictly outside model inputs. Retained `Exp9940` sealed `TIGER-Lab/MMLU-Pro` `TRAIN360/CAL240/TEST300` roles before evaluator vault materialization; `Exp9954`–`Exp9959`, `Exp9961`, and `Exp9962` keep `TEST300` labels strictly unopened; `Exp9960` opens `TEST300` labels once after authenticating `Exp9958` and `Exp9959` seals; and `Exp9963` reads only published sealed audit JSONs with `label_access_count=0`. All four GPU tasks (`Exp9954`–`Exp9956`, `Exp9961`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V840 Contract (Retaining 12 Passed Upstream Assets Incl. Unopened `Exp9940` MMLU-Pro Cohort) and Victris v41 (Exp9952–Exp9953)

`Exp9952` qualifies the 13-task V840 (`2026.12.840`) contract, isolates V780–V839 data-driven in `v840-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all twelve passed upstream assets (`Exp9774` runtime, `Exp9940` unopened 900-item `MMLU-Pro` cohort authority, plus all 10 passed transfer head authorities `Exp9933` NLI-FEVER through `Exp9799` general) plus `Exp9951` V839 lineage (keeping disqualified `Exp9942`–`Exp9944` strictly diagnostic-only), enforces the unified `verifier_check` predicate (accepting clean `-1` and info-only `0`, rejecting warn/crit), and exports runner-entry monotonic phase spans and cached manifest parsing.

`Exp9953` advances FR-11 continuous self-learning in Victris from `v40_exp9941` to `v41_exp9953` without modifying older Victris modules, integrating Online Monotone Multi-Alpha Conformal Prediction (May 2026), Corrupted-Feedback OCP Guard (Wang et al., May 2026), Paraphrase-Aware Conformal Scoring Stability (Xin et al., Oct 2026), Differentiable Coherent Factuality (`DCF`, OpenReview 2026), and 41-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — Clean 3-Shard Deterministic `L_pad=512` `MMLU-Pro` GPU1 Logits (Unified `verifier_check` + `<=1e-12` Parity vs Diagnostic `Exp9942`–`Exp9944`) and 900-Item Admission (Exp9954–Exp9957)

`Exp9954`, `Exp9955`, and `Exp9956` collect deterministic dual-pass `L_pad=512` frozen `Qwen3.8-27B` logits for all three retained `Exp9940` `MMLU-Pro` shards (`0:300`, `300:600`, `600:900`; 600 live GPU1 forwards and 30 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, unified `verifier_check` predicate, `<=1e-12` cross-run parity vs diagnostic `Exp9942`–`Exp9944`, task-linked `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, runner-entry monotonic phase spans) while archiving per-answer-token Semantic Energy (`2508.14496`), Spilled Energy (`2602.18671`), and entropy traces with zero extra GPU passes.

`Exp9957` admits all 900 `MMLU-Pro` items across `Exp9954`–`Exp9956`, cold-recomputes all 90 raw `.npy` pairs in float64 (`diff <= 1e-12`), derives symmetric 7-feature Semantic-Energy + Spilled-Energy + CORTEX contextual-residual + free-energy dispersion (`2606.19404`) features with `label_access_count=0`, and publishes hashed `TRAIN360/CAL240/TEST300`, `STREAM360` (12 domain-balanced blocks of 30), and trace views.

## Phase 3 — `MMLU-Pro` Prospective Static & 10-Source Transfer Heads (`Pure-CAL240` `FST-CP` + Multi-Alpha Monotonicity / 8-Domain `HG-CRC` / `DS-CP` / `CSA` / `CLIFT` / `e-Closure` + `TOUCKAN`), Cross-Domain Self-Learning, and Sealed `TEST300` Audit (Exp9958–Exp9960)

`Exp9958` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `MMLU-Pro` `TRAIN360/CAL240`, sealing 21 prospective item arms (10 in-domain including `localized_contrastive_energy`, `probability_length_rich`, symmetric `semantic_residual_energy` vs `semantic_residual_prob_control`, `combined_rich`, `kan_tsl_energy`, `touckan_energy` [`2610.29909`], `svgp_kan_energy`, `legacy_raw_energy`, `length_only`, plus 11 unchanged zero-shot heads from all 10 retained authorities), calibrating Lane A (`SAFER`/`SCoRE`/`SCRC`), Lane B1 (`Pure-CAL240` Primary-First `FST-CP`, `q_start=0.15`, `n_min=29`, `alpha=0.10/0.20/0.40` + Multi-Alpha Monotonicity nesting check), Lane B2 (8-domain `HG-CRC` + `DS-CP` + `CSA` + `CLIFT`), and Lane B3 (`e-Closure`) strictly before `TEST300` access.

`Exp9959` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning (`V833 PRMBench` reasoning prior vs `V838 NLI-FEVER` factual prior -> `MMLU-Pro` 8-domain `STREAM360`, 12 blocks of 30) with local helper isolation (zero `Exp9958` import), `KAN-CL` (`2605.12306`), Corrupted-Feedback OCP diagnostic shadow (May 2026), real fresh-subprocess E2E-020 exit-73 recovery (`0.0` diff), and non-interfering V840 + V839–V825 shadows.

`Exp9960` authenticates `Exp9958` and `Exp9959` seals before opening `Exp9940` `TEST300` labels once (`N=300`, 10,000 paired bootstrap draws, `seed=9940`), auditing Expert-Domain `GAP-ORACLE-DISTINCT`, symmetric `semantic_residual_energy` vs `semantic_residual_prob_control`, `touckan_energy` vs `kan_tsl_energy`, 10-source transfer reasoning-vs-factual contrast, 8-domain breakdown, `Pure-CAL240` `alpha=0.10` `FST-CP` + nesting monotonicity + `HG-CRC`/`DS-CP`/`CSA`/`CLIFT`/`e-Closure`, and shifted online learning across 300 per-unit rows.

## Phase 4 — Qualified Native `MMLU-Pro` Complete-Service Cost, Zero-Unsafe 21-Head Pure-Rust Parity, 11-Benchmark Cross-Domain Regime Law Meta-Synthesis, and Unconditional V840 Capstone (Exp9961–Exp9964)

`Exp9961` qualifies 3 fresh GPU1 processes on the first 100 sealed `MMLU-Pro` `TEST300` items (`600` live forwards, `0.0` drift, `100%` parity, controlled shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, runner-entry monotonic phase spans, unified `verifier_check` predicate), measures V840 overhead, computes frozen-LLM Amdahl ceilings, and maps 2026 external hardware/Rust leads with zero local speedup claims.

`Exp9962` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9962.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all 900 admitted `MMLU-Pro` items across all 21 item heads and all `Pure-CAL240` lanes (`<=1e-12` float64 parity, `100%` decision agreement, zero label access, `0` unsafe, runner-entry phase profiling).

`Exp9963` executes a pure-CPU, read-only, SHA256-authenticated 11-benchmark cross-domain regime synthesis (`V828`–`V840`, `N=3,200` sealed `TEST` items across `Exp9801`, `Exp9814`, `Exp9827`, `Exp9840`, `Exp9870`, `Exp9883`, `Exp9896`, `Exp9909`, `Exp9922`, `Exp9935`, `Exp9960`), computing DerSimonian-Laird random-effects pooled deltas, `Mycelium` provenance/typology stratification, leave-one-benchmark-out sensitivity, and an 11-regime transfer matrix with zero re-fitting and zero label peeking.

`Exp9964` unconditionally reconciles all 13 V840 outcomes (`Exp9952`–`Exp9964`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V839 lineage read-only (`historical_lineage_count=51`), integrates `Exp9963`'s 11-benchmark regime synthesis, asserts `milestone == "2026.12.840"` and exact `task_id` identity on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V841.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only and AST import inspection, then bounded non-blocking `health_run`; 90-pair float64 recompute, 21-arm fitting + `Pure-CAL240` calibration, 10,000-draw paired bootstrap, real E2E-020 exit-73 recovery, owned Rust `cargo build --release`/`test`/`clippy`, and 11-benchmark DerSimonian-Laird meta-synthesis. |
| Private disk | At least 15 GiB free for 90 fresh `MMLU-Pro` raw dual-pass `.npy` logit pairs, per-answer-token trace sidecars, hashed artifacts, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1 qualified) | Verify CUDA offload under exclusive `GpuLease`. Four tasks (`Exp9954`–`Exp9956` Shards A/B/C and `Exp9961` complete service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) under retained `Exp9774`'s `gpu1_fa_fp32_nographs_nb512` runtime (`L_pad=512`), logging explicit task-linked `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and runner-entry append-only monotonic phase spans. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all four GPU tasks (`Exp9954`–`Exp9956`, `Exp9961`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9953` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `Duchstf/KANELE` (FPGA'26 Best Paper on Zynq UltraScale+ MPSoC), `2512.18921`, `2509.05937`, 1M p-bit multi-FPGA DSIM, parallel inertia Ising, p-dits/p-ints, `wwillchen/ebr`, `srigas/jaxKAN`, `VlaDexa/burn-efficient-kan`, Extropic `Z1`/`THRML`, Logical Intelligence `Kona`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, uses AST import inspection, explicitly asserts `milestone=="2026.12.840"`, exact `task_id`, exact `experiment_id`, and all four severity branches of the unified `verifier_check` predicate in owned tests, initializes execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, append-only monotonic `phase_timings_s`, and `runner_identity` (plus `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, and `runner_selection` on GPU tasks), and records required field `health_run`.

`Exp9952` uses Claude Opus (`max_turns=100`) for read-only contract isolation, phase profiling, and twelve-asset retention. Formulaic MMLU-Pro Shards A/B/C, 900-item admission, and zero-unsafe 21-head pure-Rust scorer parity (`Exp9954`, `Exp9955`, `Exp9956`, `Exp9957`, `Exp9962`) use Codex `gpt-6.1-sol`. Victris v41, prospective static/10-source transfer energy, TAUTOLOGY-clean cross-domain shifted self-learning, sealed `TEST300` expert-domain audit, qualified native service cost, 11-benchmark cross-domain regime synthesis, and capstone reconciliation (`Exp9953`, `Exp9958`, `Exp9959`, `Exp9960`, `Exp9961`, `Exp9963`, `Exp9964`, each `max_turns=50`) use Claude Sonnet. All four GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9952`, `Exp9953`, and `Exp9964` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9952-contract | None; authenticate own inputs |
| exp9953-victris-monotone-corrupted-ocp | None; authenticate own inputs |
| exp9954-mmlupro-logits-a | exp9952-contract.v826_runtime_retained_score; exp9952-contract.v839_mmlupro_cohort_retained_score |
| exp9955-mmlupro-logits-b | exp9952-contract.v826_runtime_retained_score; exp9952-contract.v839_mmlupro_cohort_retained_score |
| exp9956-mmlupro-logits-c | exp9952-contract.v826_runtime_retained_score; exp9952-contract.v839_mmlupro_cohort_retained_score |
| exp9957-mmlupro-admission | exp9952-contract.v839_mmlupro_cohort_retained_score; exp9954-mmlupro-logits-a.mmlupro_logits_a_ready_score; exp9955-mmlupro-logits-b.mmlupro_logits_b_ready_score; exp9956-mmlupro-logits-c.mmlupro_logits_c_ready_score |
| exp9958-mmlupro-prospective-energy | exp9957-mmlupro-admission.mmlupro_admission_ready_score; exp9952-contract.static_methods_ready_score; exp9952-contract.v838_nlifever_heads_retained_score; exp9952-contract.v837_tool_heads_retained_score; exp9952-contract.v836_readme_heads_retained_score; exp9952-contract.v835_summ_heads_retained_score; exp9952-contract.v834_gsmplus_heads_retained_score; exp9952-contract.v833_prmbench_heads_retained_score; exp9952-contract.v831_fever_heads_retained_score; exp9952-contract.v830_qa_heads_retained_score; exp9952-contract.v829_dialogue_heads_retained_score; exp9952-contract.v828_general_heads_retained_score |
| exp9959-mmlupro-shifted-self-learning | exp9957-mmlupro-admission.mmlupro_admission_ready_score; exp9952-contract.online_methods_ready_score; exp9952-contract.v838_nlifever_heads_retained_score; exp9952-contract.v833_prmbench_heads_retained_score |
| exp9960-mmlupro-decision-audit | exp9957-mmlupro-admission.mmlupro_admission_ready_score; exp9958-mmlupro-prospective-energy.mmlupro_static_predictions_ready_score; exp9959-mmlupro-shifted-self-learning.mmlupro_online_predictions_ready_score |
| exp9961-mmlupro-complete-cost | exp9952-contract.v826_runtime_retained_score; exp9958-mmlupro-prospective-energy.mmlupro_static_predictions_ready_score; exp9959-mmlupro-shifted-self-learning.mmlupro_online_predictions_ready_score |
| exp9962-mmlupro-rust-parity | exp9957-mmlupro-admission.mmlupro_admission_ready_score; exp9958-mmlupro-prospective-energy.mmlupro_static_predictions_ready_score |
| exp9963-eleven-benchmark-regime-synthesis | exp9952-contract.contract_ready_score; exp9960-mmlupro-decision-audit.mmlupro_audit_complete_score |
| exp9964-capstone | None; authenticate own inputs |

## Task contract

Exactly 13 tasks, Exp9952 through Exp9964, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9952-contract | results/experiment_9952_v840_contract.json |
| 2 | 1 | exp9953-victris-monotone-corrupted-ocp | results/experiment_9953_v840_victris_monotone_corrupted_ocp.json |
| 3 | 2 | exp9954-mmlupro-logits-a | results/experiment_9954_v840_mmlupro_logits_a.json |
| 4 | 2 | exp9955-mmlupro-logits-b | results/experiment_9955_v840_mmlupro_logits_b.json |
| 5 | 2 | exp9956-mmlupro-logits-c | results/experiment_9956_v840_mmlupro_logits_c.json |
| 6 | 2 | exp9957-mmlupro-admission | results/experiment_9957_v840_mmlupro_admission.json |
| 7 | 3 | exp9958-mmlupro-prospective-energy | results/experiment_9958_v840_mmlupro_prospective_energy.json |
| 8 | 3 | exp9959-mmlupro-shifted-self-learning | results/experiment_9959_v840_mmlupro_shifted_self_learning.json |
| 9 | 3 | exp9960-mmlupro-decision-audit | results/experiment_9960_v840_mmlupro_decision_audit.json |
| 10 | 4 | exp9961-mmlupro-complete-cost | results/experiment_9961_v840_mmlupro_complete_cost.json |
| 11 | 4 | exp9962-mmlupro-rust-parity | results/experiment_9962_v840_mmlupro_rust_parity.json |
| 12 | 4 | exp9963-eleven-benchmark-regime-synthesis | results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json |
| 13 | 4 | exp9964-capstone | results/experiment_9964_v840_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field existence, four-field `prior_failures` compliance, operation-accurate model metadata, `gate_policy = current_milestone_only_v1` compliance, and all roadmap linters (`exclusion_manifest_lint.py`, `harness_fit_lint.py`, `overdue_priority_lint.py --strict`, `audit_roadmap_gates.py`, `canonical_url_lint.py`). Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.12.840
milestone_title: V839 Retained Runtime, Unopened MMLU-Pro 8-Domain Cohort Authority (Exp9940), & 10-Source Transfer Heads
  (NLI-FEVER+Tool-Output+README+Summ+GSM-Plus+PRMBench+FEVER+QA+Dialogue+General), Unified Verifier-Check Predicate Fixing
  V839 Info-Flag Disqualification (Exp9942-Exp9944) Across Clean 3-Shard L_pad=512 GPU1 MMLU-Pro Logits (Semantic Energy 2508.14496,
  Spilled Energy 2602.18671, CORTEX Residuals, Free-Energy Dispersion 2606.19404) & <=1e-12 Cross-Run Parity, 900-Item Admission
  & Sealed TEST300 Expert-Domain GAP-ORACLE-DISTINCT + 10-Source Transfer + Pure-CAL240 FST-CP (with Multi-Alpha Monotonicity)/8-Domain
  HG-CRC/DS-CP/CSA/CLIFT/e-Closure + TOUCKAN Audit, Cross-Domain Reasoning-vs-Factual Shifted Self-Learning (PRMBench vs NLI-FEVER
  -> MMLU-Pro, KAN-CL + Corrupted-Feedback OCP Shadow), Qualified Native Service Cost (Shared-Prep A/B + GPU Telemetry) &
  Zero-Unsafe 21-Head Pure-Rust Parity, 11-Benchmark Cross-Domain Regime Law Meta-Synthesis (V828-V840, N=3,200 Sealed TEST
  Items, Mycelium Stratification), and Victris v41
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9952-contract
  title: 'Exp9952: Qualify 13-task V840 contract with read-only historical_contract_inputs.py (V780-V839 isolation), runner-entry
    monotonic phase spans, unified verifier_check predicate (clean -1 and info-only 0), cached manifest parsing, and retain
    12 passed upstream assets (Exp9774 runtime, Exp9940 unopened MMLU-Pro cohort authority, plus all 10 passed transfer head
    authorities Exp9933-Exp9799)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9952_v840_contract.json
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
  prompt: "CONTEXT:\nV839 (2026.12.839) completed 7 experiments in 48.6 min (results/operational_retro_2026_12_839.json, sha256:eac0cc064d8f7e34a8464e0355b848906178c8039ddd5249f13f9cbbbad336b6).\
    \ Exp9939 (contract), Exp9940 (900-item 8-domain TIGER-Lab/MMLU-Pro cohort authority, answer_len_auroc=0.4872, question_len_auroc=0.4988,\
    \ TEST300 labels strictly unopened), Exp9941 (Victris v40_exp9941, offline null, external 1000 ms budget passed), and\
    \ Exp9951 (capstone, G1-G4 all true, zero identity issues) passed cleanly. Exp9942-Exp9944 finished 100 percent of their\
    \ GPU1 shard work (spot_check_max_abs_logit_error=0.0, 100 percent coverage, cold_replay passed) and disqualified SOLELY\
    \ on verifier_check because V839 required exit_code==0 and flagged_count==0 while bit-exact 0.0 emits one severity='info'\
    \ notice (max_severity=0, exit_code=1). Exp9945-Exp9950 pre-gate blocked cleanly, keeping Exp9940 TEST300 unopened.\n\
    Preserved and retained assets on disk:\n- Preserved V839 design: openspec/change-proposals/research-roadmap-v839-preserved-20261208.md\
    \ (sha256:a5bfb555197ef3a0764a6eacfbb3918d9f4c9dbf9ce2e4b9457a1a01c79aa902)\n- Preserved V839 queue: openspec/change-proposals/research-roadmap-v839-queue-preserved-20261208.yaml\
    \ (sha256:7c3af113cccf14b82098c4311cda8e8d4c43e06e7cacaf74e92d9eb0191f8b58)\n- V839 contract inputs: openspec/change-proposals/v839-contract-inputs.json\
    \ (sha256:63f137305851a9ac16b5560731c51657462c93d7383f4ffa1a3c36143bc9bd5e)\n- V839 capstone inputs: openspec/change-proposals/v839-capstone-inputs.json\
    \ (sha256:7054275eef5cba5c177d7d56bb28e65459c722556f8c39f96c4ca9b237dc2ec7)\n- V839 capstone: results/experiment_9951_v839_capstone.json\
    \ (sha256:d46ab3a7ab955ae576c49b93f13ed38666169b4c2d3d1034c628dc17af4caed0)\n- V839 operational retro: results/operational_retro_2026_12_839.json\
    \ (sha256:eac0cc064d8f7e34a8464e0355b848906178c8039ddd5249f13f9cbbbad336b6)\n- Exp9774 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n- Exp9940 MMLU-Pro cohort: results/experiment_9940_v839_mmlupro_cohort_authority.json\
    \ (sha256:0d079174c6e4559be2fcb7deb499ef1c956e33a845245613952926142c72cd4a; public_roster sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b;\
    \ evaluator_labels sha256:4453cc1773b690ef806c2e21c1e0c15381615c0ca56cbda8116d113ac4e264b7)\n- 10 passed transfer head\
    \ authorities: Exp9799 (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d), Exp9812 (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711),\
    \ Exp9825 (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a), Exp9838 (sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830),\
    \ Exp9868 (sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75), Exp9881 (sha256:6d33b9de43366db801d585558a7cdd25b214f1ec7be43cc3e0ca84452d3e0e1c),\
    \ Exp9894 (sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12), Exp9907 (sha256:6c22ae7a85657b94843afb5c8e52b1e819340248b918dbfab84750e4317d12a6),\
    \ Exp9920 (sha256:76a0c1af8605edb7c839d3e8c1c072b2d41873e206a3434928c1bb26da3ec7d9), Exp9933 (sha256:336196c8f8a574c567e585dd8bea1f0bc56b9edf3cbd9ca13f05862e1007f62c)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v839_contract.py (READ-ONLY passed V839 reference)\n- python/carnot/reporting/v839_contract_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9939_v839_contract.py (READ-ONLY)\n- openspec/change-proposals/v839-contract-inputs.json\
    \ (READ-ONLY)\n- python/carnot/reporting/historical_contract_inputs.py (READ-ONLY; NEVER modify)\n- research-roadmap.yaml\
    \ and openspec/change-proposals/research-roadmap-vNEXT.md\n\nTASK:\nQualify the 13-task V840 (2026.12.840) contract (Exp9952-Exp9964)\
    \ without modifying historical_contract_inputs.py or any pre-existing shared Python module.\n1. Create ONLY new V840-owned\
    \ files:\n   - openspec/capabilities/v840-contract-9952/spec.md\n   - openspec/change-proposals/v840-contract-inputs.json\n\
    \   - python/carnot/reporting/v840_contract_evidence.py\n   - python/carnot/reporting/v840_contract.py\n   - scripts/experiments/experiment_9952_v840_contract.py\n\
    \   - tests/python/test_v840_contract_9952.py\n2. Isolate V780-V839 lineage data-driven inside v840-contract-inputs.json,\
    \ assert historical_contract_inputs.py unmodified, verify byte-for-byte embedded YAML parity between research-roadmap.yaml\
    \ and research-roadmap-vNEXT.md, and verify all 13 tasks Exp9952-Exp9964, brace formatting, gated_on cross-references,\
    \ and four-field prior_failures.\n3. Directly authenticate and retain all TWELVE passed upstream assets (Exp9774 runtime,\
    \ Exp9940 unopened MMLU-Pro cohort authority with label_access_count=0, plus all 10 passed transfer head authorities Exp9799-Exp9933)\
    \ plus V839 lineage (Exp9951) and method authorities. Keep disqualified Exp9942-Exp9944 strictly diagnostic-only.\n4.\
    \ Emit runner-entry append-only monotonic phase_timings_s, cached_manifest_profile, AST-only importer check, and owned\
    \ tests covering milestone/task_id/experiment_id and all four unified verifier_check severity branches.\n\nVALIDATION\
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
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE TO READ FIRST files and print a flushed progress line before\
    \ and after reading.\n2. Create openspec/capabilities/v840-contract-9952/spec.md and openspec/change-proposals/v840-contract-inputs.json\
    \ with flushed progress lines after each file.\n3. Write v840_contract_evidence.py, v840_contract.py, experiment_9952_v840_contract.py,\
    \ and test_v840_contract_9952.py in chunks <=200 lines with flushed progress lines between calls.\n4. Run all owned gating\
    \ checks (pytest 100.0 percent coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage,\
    \ cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9952_v840_contract.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9952), task_id (\"exp9952-contract\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_contract\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"\
    not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9952), reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, cached_manifest_profile, health_run.\n- honest_verdict:\
    \ complete_positive_v840_contract or complete_disqualified_v840_contract.\n- verdict_class: positive | disqualified |\
    \ blocked | null | partial.\n- contract_ready_score: integer 0/1.\n- v826_runtime_retained_score: integer 0/1.\n- v839_mmlupro_cohort_retained_score:\
    \ integer 0/1.\n- v838_nlifever_heads_retained_score: integer 0/1.\n- v837_tool_heads_retained_score: integer 0/1.\n-\
    \ v836_readme_heads_retained_score: integer 0/1.\n- v835_summ_heads_retained_score: integer 0/1.\n- v834_gsmplus_heads_retained_score:\
    \ integer 0/1.\n- v833_prmbench_heads_retained_score: integer 0/1.\n- v831_fever_heads_retained_score: integer 0/1.\n\
    - v830_qa_heads_retained_score: integer 0/1.\n- v829_dialogue_heads_retained_score: integer 0/1.\n- v828_general_heads_retained_score:\
    \ integer 0/1.\n- v839_lineage_retained_score: integer 0/1.\n- source_ready_score: integer 0/1.\n- static_methods_ready_score:\
    \ integer 0/1.\n- online_methods_ready_score: integer 0/1.\n- replay_authority_ready_score: integer 0/1.\n- historical_contract_inputs_unmodified\
    \ (true), preserved_v839_reference, retained_exp9774_reference, retained_exp9940_reference, retained_exp9799_reference,\
    \ retained_exp9812_reference, retained_exp9825_reference, retained_exp9838_reference, retained_exp9868_reference, retained_exp9881_reference,\
    \ retained_exp9894_reference, retained_exp9907_reference, retained_exp9920_reference, retained_exp9933_reference, diagnostic_v839_shards_summary,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9952_v840_contract.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9953-victris-monotone-corrupted-ocp
  title: 'Exp9953: Advance Victris FR-11 continuous self-learning to v41_exp9953 with Online Monotone Multi-Alpha Conformal
    Prediction (arXiv May 2026), Corrupted-Feedback OCP Guard (Wang et al. May 2026), Paraphrase-Aware Conformal Scoring Stability
    Diagnostic (Xin et al. Oct 2026), Differentiable Coherent Factuality DCF (OpenReview 2026), and 41-generation Conformal
    Elo (1000ms external budget only)'
  phase: 1
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9953_v840_victris_monotone_corrupted_ocp.json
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
  prompt: "CONTEXT:\nV839 Exp9941 (results/experiment_9941_v839_victris_clift_crc_routing.json, sha256:071aef488eb1d468e24c7bd0527087cafb87a09425ea94a80f77519df885fff3)\
    \ qualified Victris v40_exp9941 offline cleanly under current_milestone_only_v1 (verdict_class=null, heldout_matches_played=0,\
    \ external 1000 ms reply budget passed). V840 advances Victris FR-11 continuous self-learning to v41_exp9953 with (1)\
    \ Online Monotone Multi-Alpha Conformal Prediction (arXiv May 2026 \u2014 strictly nested coverage across alpha in [0.10,\
    \ 0.20, 0.40]), (2) Corrupted-Feedback OCP Guard (Wang, Zecchin, Simeone, May 2026), (3) Paraphrase/Symmetry-Aware Conformal\
    \ Scoring Stability Diagnostic (Xin et al., Oct 2026), and (4) Differentiable Coherent Factuality (DCF, OpenReview 2026),\
    \ plus 41-generation Conformal Elo.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/victris_clift_crc_routing_9941.py\
    \ (READ-ONLY passed V839 reference)\n- scripts/experiments/experiment_9941_v839_victris_clift_crc_routing.py (READ-ONLY)\n\
    - tests/python/test_victris_clift_crc_routing_9941.py (READ-ONLY)\n\nTASK:\nImplement Victris v41_exp9953 in new V840-owned\
    \ files only (never modify older Victris modules).\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-victris-monotone-corrupted-ocp-9953/spec.md\n\
    \   - python/carnot/victris/victris_monotone_corrupted_ocp_9953.py\n   - scripts/experiments/experiment_9953_v840_victris_monotone_corrupted_ocp.py\n\
    \   - tests/python/test_victris_monotone_corrupted_ocp_9953.py\n2. Authenticate Exp9941 read-only and implement v41_exp9953\
    \ combining Online Monotone Multi-Alpha OCP, Corrupted-Feedback OCP filtering, Paraphrase/Symmetry stability diagnostics,\
    \ DCF threshold adaptation, and 41-generation Conformal Elo.\n3. Enforce ONLY the external 1000 ms Victris reply budget\
    \ as a timing gate. If arena-sim is absent, qualify cleanly offline (verdict_class='null', heldout_matches_played=0, arena_strength_established=false,\
    \ victris_v41_ready_score=1).\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE TO READ FIRST files and print\
    \ a flushed progress line before and after reading.\n2. Create spec.md and write victris_monotone_corrupted_ocp_9953.py,\
    \ experiment_9953_v840_victris_monotone_corrupted_ocp.py, and test_victris_monotone_corrupted_ocp_9953.py in chunks <=200\
    \ lines with flushed progress lines.\n3. Run v41_exp9953 controllers and 41-generation Conformal Elo with flushed progress\
    \ lines at each stage.\n4. Run all owned gating checks (pytest 100.0 percent coverage, AST importer check, ruff check,\
    \ ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint\
    \ --strict) with flushed progress lines before and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false),\
    \ publish results/experiment_9953_v840_victris_monotone_corrupted_ocp.json, and print a final flushed summary.\n- Emit\
    \ a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary, before and after every minute-scale call\
    \ (model load, inference, subprocess, benchmark, test suite), and inside long loops (at least once every 60s) so no silence\
    \ gap ever approaches 600s.\n- Write any file over 200 lines in chunks of at most 200 lines with a flushed progress message\
    \ between tool calls.\n- Stop measurement by 3300s, reserving 1200s for verification and 300s for publication within the\
    \ 4800s hard cap.\n- Include owned unit tests explicitly asserting: (a) artifact milestone == \"2026.12.840\", exact task_id,\
    \ and exact integer experiment_id; and (b) verifier_check passes on clean (max_severity=-1, exit_code=0, flags=[]), passes\
    \ on info-only (max_severity=0, exit_code=1, severity='info'), and fails closed on warning (max_severity=1) and critical\
    \ (max_severity=2), BEFORE publishing the canonical deliverable JSON.\n- Initialize the execution phase clock strictly\
    \ at runner entry (never backdating to a pre-run agent file) and record append-only disjoint monotonic phase_timings_s\
    \ spans (never relying on disk mtime).\n- Run owned pytest with 100.0 percent statement coverage (zero exclusions), ruff\
    \ check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout cold replay, scripts/adversarial_verify.py\
    \ --json using the unified V840 predicate: PASS iff (not timed_out) and exit_code in (0, 1) and len(reports) >= 1 and\
    \ all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0 and all(f.get('severity') == 'info' for f in r.get('flags',\
    \ [])) for r in reports) (so warning_count == 0 and critical_count == 0; accepts BOTH clean flag_count == 0 with max_severity\
    \ == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error\
    \ == 0.0 [fixing V839 Exp9942-Exp9944], while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py\
    \ --strict BEFORE publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false)\
    \ recording ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9953), task_id\
    \ (\"exp9953-victris-monotone-corrupted-ocp\"), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"\
    ), inference_substrate (\"no_model_load_victris_v41\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9953),\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_positive_victris_v41_monotone_corrupted_ocp or complete_null_victris_v41_monotone_corrupted_ocp or complete_disqualified_victris_v41_monotone_corrupted_ocp.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- victris_v41_ready_score: integer 0/1.\n- external_1000ms_budget_passed\
    \ (bool), max_tick_ms, arena_strength_established, heldout_matches_played, monotone_multialpha_ocp_summary, corrupted_feedback_ocp_summary,\
    \ paraphrase_stability_summary, dcf_threshold_summary, conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9953_v840_victris_monotone_corrupted_ocp.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9954-mmlupro-logits-a
  title: 'Exp9954: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits & per-answer-token contrastive energy,
    Semantic Energy free-energy/margin (arXiv:2508.14496), Spilled Energy (2602.18671), and entropy traces for retained Exp9940
    MMLU-Pro Shard A (0:300, 600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check, unified verifier_check fixing Exp9942,
    <=1e-12 cross-run parity vs diagnostic Exp9942, GPU telemetry & runner-entry phase profiler)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9954_v840_mmlupro_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9952-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v839_mmlupro_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9942-mmlupro-logits-a
    verdict: complete_disqualified_v839_mmlupro_logits_a
    addressed_by: "In V839, Exp9942 (sha256:02c41b3b7999911e95ce07d22158c817cdaf2671069c0e87e56bcade133b5862) completed 100\
      \ percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,\
      \ 100 percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0\
      \ and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) \u2014 identical\
      \ to passed V838 Exp9929. Exp9954 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only\
      \ 0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9942."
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
  prompt: "CONTEXT:\nCollect deterministic dual-pass L_pad=512 logits from frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 under retained Exp9774's gpu1_fa_fp32_nographs_nb512 runtime for retained Exp9940 MMLU-Pro Shard A (items 0:300\
    \ of Exp9940 public_roster.json sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b, 300 items = 600\
    \ live GPU1 forwards, generated_tokens=0, label_access_count=0). In V839, Exp9942 (sha256:02c41b3b7999911e95ce07d22158c817cdaf2671069c0e87e56bcade133b5862)\
    \ collected all 300 items cleanly with spot_check_max_abs_logit_error=0.0 and disqualified SOLELY because V839 rejected\
    \ info-only exit_code=1 / max_severity=0. Exp9954 fixes verifier_check mechanically, re-collects Shard A cleanly with\
    \ per-answer-token Semantic Energy (2508.14496), Spilled Energy (2602.18671), and entropy traces, and cross-checks <=1e-12\
    \ feature parity against diagnostic Exp9942.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_logits_a_9942.py\
    \ (READ-ONLY V839 reference \u2014 replace verifier_check with unified V840 predicate accepting info-only max_severity<=0\
    \ & add diagnostic cross-run parity vs Exp9942)\n- python/carnot/reporting/nlifever_logits_a_9929.py (READ-ONLY passed\
    \ V838 reference)\n- scripts/experiments/experiment_9942_v839_mmlupro_logits_a.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ and results/experiment_9940_v839_mmlupro_cohort_authority.json\n\nTASK:\nImplement and execute MMLU-Pro Shard A collection\
    \ in new V840-owned files only.\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-logits-a-9954/spec.md\n\
    \   - python/carnot/reporting/mmlupro_logits_a_9954.py\n   - scripts/experiments/experiment_9954_v840_mmlupro_logits_a.py\n\
    \   - tests/python/test_v840_mmlupro_logits_a_9954.py\n2. Acquire exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1)\
    \ with Exp9774's exact env vars (CUBLAS_WORKSPACE_CONFIG=:4096:8, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1,\
    \ flash_attn=True, n_ctx=512, n_batch=512, logits_all=True). NEVER read evaluator_labels.json (label_access_count=0).\n\
    3. Run 600 live forwards for Shard A (0:300), save 30 raw float32 .npy pairs, verify spot_check_max_abs_logit_error ==\
    \ 0.0, verify cross_run_vs_exp9942_max_abs_diff <= 1e-12 against diagnostic Exp9942, and archive per-answer-token energy/free-energy/margin/spilled/entropy\
    \ traces.\n4. Emit task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    , and runner-entry append-only monotonic phase_timings_s.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_logits_a_9954.py,\
    \ experiment_9954_v840_mmlupro_logits_a.py, and test_v840_mmlupro_logits_a_9954.py in chunks <=200 lines with flushed\
    \ progress lines.\n3. Print flushed progress lines before/after model load, every 25 items during the 300-item GPU1 loop,\
    \ and after saving raw pairs, traces, and cross-run parity vs Exp9942.\n4. Run all owned gating checks (pytest 100.0 percent\
    \ coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial_verify\
    \ --json accepting clean -1 and info-only 0, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9954_v840_mmlupro_logits_a.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9954), task_id (\"exp9954-mmlupro-logits-a\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_gguf_qwen38_27b_pad512_dual_pass\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS\
    \ ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (dict with hf_id, sha256, n_gpu_layers, flash_attn true), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9954), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"\
    ), health_run.\n- honest_verdict: complete_positive_v840_mmlupro_logits_a or complete_disqualified_v840_mmlupro_logits_a.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- mmlupro_logits_a_ready_score: integer 0/1.\n-\
    \ shard_id (\"A\"), item_count (300), total_live_forwards (600), raw_pair_count (30), spot_check_max_abs_logit_error (0.0),\
    \ cross_run_vs_exp9942_max_abs_diff, label_access_count (0), shard_features_reference, raw_pairs_manifest_reference, token_traces_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9954_v840_mmlupro_logits_a.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9955-mmlupro-logits-b
  title: 'Exp9955: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits & per-answer-token contrastive energy,
    Semantic Energy free-energy/margin (arXiv:2508.14496), Spilled Energy (2602.18671), and entropy traces for retained Exp9940
    MMLU-Pro Shard B (300:600, 600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check, unified verifier_check fixing Exp9943,
    <=1e-12 cross-run parity vs diagnostic Exp9943, GPU telemetry & runner-entry phase profiler)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9955_v840_mmlupro_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9952-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v839_mmlupro_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9943-mmlupro-logits-b
    verdict: complete_disqualified_v839_mmlupro_logits_b
    addressed_by: "In V839, Exp9943 (sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c) completed 100\
      \ percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,\
      \ 100 percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0\
      \ and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) \u2014 identical\
      \ to passed V838 Exp9929. Exp9955 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only\
      \ 0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9943."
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
  prompt: "CONTEXT:\nCollect deterministic dual-pass L_pad=512 logits from frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 under retained Exp9774's gpu1_fa_fp32_nographs_nb512 runtime for retained Exp9940 MMLU-Pro Shard B (items 300:600\
    \ of Exp9940 public_roster.json sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b, 300 items = 600\
    \ live GPU1 forwards, generated_tokens=0, label_access_count=0). In V839, Exp9943 (sha256:5af6605d505697a13a346604d6c9cd3c7e7bf4a644ee48967ff09ee86dd7176c)\
    \ collected all 300 items cleanly with spot_check_max_abs_logit_error=0.0 and disqualified SOLELY because V839 rejected\
    \ info-only exit_code=1 / max_severity=0. Exp9955 fixes verifier_check mechanically, re-collects Shard B cleanly with\
    \ per-answer-token Semantic Energy (2508.14496), Spilled Energy (2602.18671), and entropy traces, and cross-checks <=1e-12\
    \ feature parity against diagnostic Exp9943.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_logits_b_9943.py\
    \ (READ-ONLY V839 reference \u2014 replace verifier_check with unified V840 predicate accepting info-only max_severity<=0\
    \ & add diagnostic cross-run parity vs Exp9943)\n- python/carnot/reporting/nlifever_logits_a_9929.py (READ-ONLY passed\
    \ V838 reference)\n- scripts/experiments/experiment_9943_v839_mmlupro_logits_b.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ and results/experiment_9940_v839_mmlupro_cohort_authority.json\n\nTASK:\nImplement and execute MMLU-Pro Shard B collection\
    \ in new V840-owned files only.\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-logits-b-9955/spec.md\n\
    \   - python/carnot/reporting/mmlupro_logits_b_9955.py\n   - scripts/experiments/experiment_9955_v840_mmlupro_logits_b.py\n\
    \   - tests/python/test_v840_mmlupro_logits_b_9955.py\n2. Acquire exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1)\
    \ with Exp9774's exact env vars (CUBLAS_WORKSPACE_CONFIG=:4096:8, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1,\
    \ flash_attn=True, n_ctx=512, n_batch=512, logits_all=True). NEVER read evaluator_labels.json (label_access_count=0).\n\
    3. Run 600 live forwards for Shard B (300:600), save 30 raw float32 .npy pairs, verify spot_check_max_abs_logit_error\
    \ == 0.0, verify cross_run_vs_exp9943_max_abs_diff <= 1e-12 against diagnostic Exp9943, and archive per-answer-token energy/free-energy/margin/spilled/entropy\
    \ traces.\n4. Emit task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    , and runner-entry append-only monotonic phase_timings_s.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_logits_b_9955.py,\
    \ experiment_9955_v840_mmlupro_logits_b.py, and test_v840_mmlupro_logits_b_9955.py in chunks <=200 lines with flushed\
    \ progress lines.\n3. Print flushed progress lines before/after model load, every 25 items during the 300-item GPU1 loop,\
    \ and after saving raw pairs, traces, and cross-run parity vs Exp9943.\n4. Run all owned gating checks (pytest 100.0 percent\
    \ coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial_verify\
    \ --json accepting clean -1 and info-only 0, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9955_v840_mmlupro_logits_b.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9955), task_id (\"exp9955-mmlupro-logits-b\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_gguf_qwen38_27b_pad512_dual_pass\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS\
    \ ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (dict with hf_id, sha256, n_gpu_layers, flash_attn true), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9955), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"\
    ), health_run.\n- honest_verdict: complete_positive_v840_mmlupro_logits_b or complete_disqualified_v840_mmlupro_logits_b.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- mmlupro_logits_b_ready_score: integer 0/1.\n-\
    \ shard_id (\"B\"), item_count (300), total_live_forwards (600), raw_pair_count (30), spot_check_max_abs_logit_error (0.0),\
    \ cross_run_vs_exp9943_max_abs_diff, label_access_count (0), shard_features_reference, raw_pairs_manifest_reference, token_traces_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9955_v840_mmlupro_logits_b.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9956-mmlupro-logits-c
  title: 'Exp9956: Collect deterministic dual-pass L_pad=512 frozen Qwen3.8-27B logits & per-answer-token contrastive energy,
    Semantic Energy free-energy/margin (arXiv:2508.14496), Spilled Energy (2602.18671), and entropy traces for retained Exp9940
    MMLU-Pro Shard C (600:900, 600 live GPU1 forwards, 30 raw .npy pairs, 0.0 spot-check, unified verifier_check fixing Exp9944,
    <=1e-12 cross-run parity vs diagnostic Exp9944, GPU telemetry & runner-entry phase profiler)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9956_v840_mmlupro_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9952-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v839_mmlupro_cohort_retained_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9944-mmlupro-logits-c
    verdict: complete_disqualified_v839_mmlupro_logits_c
    addressed_by: "In V839, Exp9944 (sha256:cb8fe45c1c7b948e81c12b629c2241b4496e0a18b68385d7cfb0685dc538f0a7) completed 100\
      \ percent of its GPU1 work cleanly (300 items, 600 forwards, 30 raw .npy pairs, spot_check_max_abs_logit_error=0.0,\
      \ 100 percent owned coverage, cold_replay passed) and disqualified SOLELY on verifier_check because V839 required exit_code==0\
      \ and flagged_count==0 while bit-exact 0.0 emits one severity='info' notice (max_severity=0, exit_code=1) \u2014 identical\
      \ to passed V838 Exp9929. Exp9956 enforces the unified V840 verifier_check predicate (accepting clean -1 and info-only\
      \ 0, failing closed on warn/crit) and verifies <=1e-12 cross-run parity against diagnostic Exp9944."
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
  prompt: "CONTEXT:\nCollect deterministic dual-pass L_pad=512 logits from frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 under retained Exp9774's gpu1_fa_fp32_nographs_nb512 runtime for retained Exp9940 MMLU-Pro Shard C (items 600:900\
    \ of Exp9940 public_roster.json sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b, 300 items = 600\
    \ live GPU1 forwards, generated_tokens=0, label_access_count=0). In V839, Exp9944 (sha256:cb8fe45c1c7b948e81c12b629c2241b4496e0a18b68385d7cfb0685dc538f0a7)\
    \ collected all 300 items cleanly with spot_check_max_abs_logit_error=0.0 and disqualified SOLELY because V839 rejected\
    \ info-only exit_code=1 / max_severity=0. Exp9956 fixes verifier_check mechanically, re-collects Shard C cleanly with\
    \ per-answer-token Semantic Energy (2508.14496), Spilled Energy (2602.18671), and entropy traces, and cross-checks <=1e-12\
    \ feature parity against diagnostic Exp9944.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_logits_c_9944.py\
    \ (READ-ONLY V839 reference \u2014 replace verifier_check with unified V840 predicate accepting info-only max_severity<=0\
    \ & add diagnostic cross-run parity vs Exp9944)\n- python/carnot/reporting/nlifever_logits_a_9929.py (READ-ONLY passed\
    \ V838 reference)\n- scripts/experiments/experiment_9944_v839_mmlupro_logits_c.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ and results/experiment_9940_v839_mmlupro_cohort_authority.json\n\nTASK:\nImplement and execute MMLU-Pro Shard C collection\
    \ in new V840-owned files only.\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-logits-c-9956/spec.md\n\
    \   - python/carnot/reporting/mmlupro_logits_c_9956.py\n   - scripts/experiments/experiment_9956_v840_mmlupro_logits_c.py\n\
    \   - tests/python/test_v840_mmlupro_logits_c_9956.py\n2. Acquire exclusive GpuLease on GPU1 (CUDA_VISIBLE_DEVICES=1)\
    \ with Exp9774's exact env vars (CUBLAS_WORKSPACE_CONFIG=:4096:8, GGML_CUDA_DISABLE_GRAPHS=1, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1,\
    \ flash_attn=True, n_ctx=512, n_batch=512, logits_all=True). NEVER read evaluator_labels.json (label_access_count=0).\n\
    3. Run 600 live forwards for Shard C (600:900), save 30 raw float32 .npy pairs, verify spot_check_max_abs_logit_error\
    \ == 0.0, verify cross_run_vs_exp9944_max_abs_diff <= 1e-12 against diagnostic Exp9944, and archive per-answer-token energy/free-energy/margin/spilled/entropy\
    \ traces.\n4. Emit task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1, runner_selection=\"single_gpu_leased_gpu1\"\
    , and runner-entry append-only monotonic phase_timings_s.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This\
    \ policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and\
    \ verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_logits_c_9956.py,\
    \ experiment_9956_v840_mmlupro_logits_c.py, and test_v840_mmlupro_logits_c_9956.py in chunks <=200 lines with flushed\
    \ progress lines.\n3. Print flushed progress lines before/after model load, every 25 items during the 300-item GPU1 loop,\
    \ and after saving raw pairs, traces, and cross-run parity vs Exp9944.\n4. Run all owned gating checks (pytest 100.0 percent\
    \ coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial_verify\
    \ --json accepting clean -1 and info-only 0, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9956_v840_mmlupro_logits_c.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9956), task_id (\"exp9956-mmlupro-logits-c\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_gguf_qwen38_27b_pad512_dual_pass\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS\
    \ ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (dict with hf_id, sha256, n_gpu_layers, flash_attn true), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9956), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"\
    ), health_run.\n- honest_verdict: complete_positive_v840_mmlupro_logits_c or complete_disqualified_v840_mmlupro_logits_c.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- mmlupro_logits_c_ready_score: integer 0/1.\n-\
    \ shard_id (\"C\"), item_count (300), total_live_forwards (600), raw_pair_count (30), spot_check_max_abs_logit_error (0.0),\
    \ cross_run_vs_exp9944_max_abs_diff, label_access_count (0), shard_features_reference, raw_pairs_manifest_reference, token_traces_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9956_v840_mmlupro_logits_c.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9957-mmlupro-admission
  title: 'Exp9957: Clean 900-item MMLU-Pro admission across Shards A/B/C (Exp9954-Exp9956) + 90-pair float64 cold recompute
    (diff<=1e-12) + symmetric Semantic-Energy (2508.14496), Spilled-Energy (2602.18671), CORTEX contextual-residual, and free-energy
    dispersion features (2606.19404) + zero label access'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9957_v840_mmlupro_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9952-contract
    artifact_field: v839_mmlupro_cohort_retained_score
    op: ==
    value: 1
  - upstream: exp9954-mmlupro-logits-a
    artifact_field: mmlupro_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9955-mmlupro-logits-b
    artifact_field: mmlupro_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9956-mmlupro-logits-c
    artifact_field: mmlupro_logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nAuthenticate all three V840 MMLU-Pro shards (Exp9954-Exp9956) against retained Exp9940's public_roster.json\
    \ (sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b), cold-recompute all 90 raw .npy logit pairs\
    \ in float64 (diff <= 1e-12), and derive symmetric 7-feature Semantic-Energy (2508.14496), Spilled-Energy (2602.18671),\
    \ CORTEX contextual-residual (Jun 2026, disclosing frozen-logit adaptation), and free-energy dispersion (2606.19404, disclosing\
    \ zero attention-Laplacian hooks) features, with label_access_count=0.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/nlifever_admission_9932.py\
    \ (READ-ONLY passed V838 reference)\n- scripts/experiments/experiment_9932_v838_nlifever_admission.py (READ-ONLY)\n- tests/python/test_v838_nlifever_admission_9932.py\
    \ (READ-ONLY)\n- results/experiment_9940_v839_mmlupro_cohort_authority.json and results/experiment_995[456]_v840_mmlupro_logits_*.json\n\
    \nTASK:\nImplement and run clean 900-item MMLU-Pro admission in new V840-owned files only.\n1. Create ONLY new V840-owned\
    \ files:\n   - openspec/capabilities/v840-mmlupro-admission-9957/spec.md\n   - python/carnot/reporting/mmlupro_admission_9957.py\n\
    \   - scripts/experiments/experiment_9957_v840_mmlupro_admission.py\n   - tests/python/test_v840_mmlupro_admission_9957.py\n\
    2. Verify 900-item shard union, zero duplicates/missing/NaNs/Infs, and float64 cold recompute parity <=1e-12 across all\
    \ 90 raw .npy pairs. Never read labels (label_access_count=0).\n3. Derive symmetric 7-feature semantic_residual_energy\
    \ and semantic_residual_prob_control views, plus hashed TRAIN360/CAL240/TEST300 views, domain-balanced STREAM360 (12 blocks\
    \ of 30 across 8 domains), and trace sidecars.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides\
    \ any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including\
    \ contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone creates or\
    \ changes. Those checks include every existing test that imports a changed module. If there is nothing to check, or a\
    \ check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_admission_9957.py,\
    \ experiment_9957_v840_mmlupro_admission.py, and test_v840_mmlupro_admission_9957.py in chunks <=200 lines with flushed\
    \ progress lines.\n3. Print flushed progress lines before/after shard authentication, every 15 pairs during 90-pair float64\
    \ recompute, and after writing admitted feature views and STREAM360.\n4. Run all owned gating checks (pytest 100.0 percent\
    \ coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial_verify\
    \ --json, verdict_row_consistency_lint --strict) with flushed progress lines before and after each check.\n5. Run the\
    \ time-limited post-gate health_run (affects_gate=false), publish results/experiment_9957_v840_mmlupro_admission.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9957), task_id (\"exp9957-mmlupro-admission\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_mmlupro_admission\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (dict pinning Qwen3.8-27B metadata, inference_invoked false), generated_tokens (0), verifier_is_oracle (false), random_seed\
    \ (9957), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n-\
    \ honest_verdict: complete_positive_v840_mmlupro_admission or complete_disqualified_v840_mmlupro_admission.\n- verdict_class:\
    \ positive | disqualified | blocked | null | partial.\n- mmlupro_admission_ready_score: integer 0/1.\n- item_count (900),\
    \ raw_pair_recompute_count (90), max_abs_recompute_diff, label_access_count (0), admitted_features_reference, stream360_reference,\
    \ token_traces_union_reference, domain_counts_by_role, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9957_v840_mmlupro_admission.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9958-mmlupro-prospective-energy
  title: 'Exp9958: Fit and seal 21 prospective MMLU-Pro item arms (10 in-domain incl. localized_contrastive_energy, probability_length_rich,
    symmetric semantic_residual_energy vs semantic_residual_prob_control, combined_rich, kan_tsl_energy, touckan_energy [2610.29909],
    svgp_kan_energy, legacy_raw_energy, length_only + 11 unchanged zero-shot heads from all 10 retained upstream authorities)
    and calibrate Pure-CAL240 FST-CP (with Multi-Alpha Monotonicity check)/8-Domain HG-CRC/DS-CP/CSA/CLIFT/e-Closure strictly
    before TEST300 access'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9958_v840_mmlupro_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9957-mmlupro-admission
    artifact_field: mmlupro_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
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
  prompt: "CONTEXT:\nFulfill CLAUDE.md's Energy-Based Calibrated-Decision Training Floor on MMLU-Pro TRAIN360/CAL240 strictly\
    \ before any TEST300 label access (test300_label_access_count=0). Fit and seal 21 prospective item arms: 10 in-domain\
    \ (localized_contrastive_energy primary, probability_length_rich control, symmetric semantic_residual_energy vs semantic_residual_prob_control,\
    \ combined_rich, kan_tsl_energy, touckan_energy [arXiv:2610.29909], svgp_kan_energy, legacy_raw_energy, length_only) plus\
    \ 11 unchanged zero-shot transfer heads from ALL 10 retained upstream authorities (Exp9933 NLI-FEVER through Exp9799 general).\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/nlifever_prospective_energy_9933.py (READ-ONLY passed V838 reference)\n\
    - scripts/experiments/experiment_9933_v838_nlifever_prospective_energy.py (READ-ONLY)\n- tests/python/test_v838_nlifever_prospective_energy_9933.py\
    \ (READ-ONLY)\n- results/experiment_9957_v840_mmlupro_admission.json and results/experiment_9952_v840_contract.json\n\n\
    TASK:\nFit, calibrate, and cryptographically seal all 21 MMLU-Pro static & transfer arms in new V840-owned files only.\n\
    1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-prospective-energy-9958/spec.md\n   - python/carnot/reporting/mmlupro_prospective_energy_9958.py\n\
    \   - scripts/experiments/experiment_9958_v840_mmlupro_prospective_energy.py\n   - tests/python/test_v840_mmlupro_prospective_energy_9958.py\n\
    2. Fit 10 in-domain heads strictly on TRAIN360 (test300_labels_accessed=false, test300_label_access_count=0). Load all\
    \ 11 upstream zero-shot heads read-only (fitted_heads_parameters_unchanged=true).\n3. Calibrate Lane A (SAFER/SCoRE/SCRC),\
    \ Lane B1 (Pure-CAL240 Primary-First FST-CP, q_start=0.15, n_min=29, alpha in [0.10, 0.20, 0.40], cal240_touched_before_pure_cert=false,\
    \ plus Multi-Alpha Monotonicity nesting check per May 2026 arXiv Online Monotone CP), Lane B2 (8-domain HG-CRC [2607.24562]\
    \ + DS-CP + CSA + CLIFT), and Lane B3 (e-Closure) strictly on CAL240.\n4. Score all 900 items and seal fitted_heads.json,\
    \ full_predictions.json, and prediction_seal.json with SHA256.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30).\
    \ This policy overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates\
    \ and verdicts, including contract_ready_score and every other *_ready_score, depend only on checks of the code that this\
    \ milestone creates or changes. Those checks include every existing test that imports a changed module. If there is nothing\
    \ to check, or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards,\
    \ repository-wide suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact\
    \ field health_run is required: record what ran, and every failure and timeout. A health run result never changes a gate,\
    \ a verdict, or a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement.\
    \ It is never part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget\
    \ remains a gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_prospective_energy_9958.py,\
    \ experiment_9958_v840_mmlupro_prospective_energy.py, and test_v840_mmlupro_prospective_energy_9958.py in chunks <=200\
    \ lines with flushed progress lines.\n3. Print flushed progress lines after fitting in-domain arms, scoring transfer arms,\
    \ calibrating Pure-CAL240 lanes (including multi-alpha nesting check), and sealing predictions.\n4. Run all owned gating\
    \ checks (pytest 100.0 percent coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage,\
    \ cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9958_v840_mmlupro_prospective_energy.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9958), task_id (\"exp9958-mmlupro-prospective-energy\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_mmlupro_prospective_static\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9958),\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_positive_v840_mmlupro_prospective_static or complete_disqualified_v840_mmlupro_prospective_static.\n- verdict_class:\
    \ positive | disqualified | blocked | null | partial.\n- mmlupro_static_predictions_ready_score: integer 0/1.\n- arm_count\
    \ (21), primary_arm (\"localized_contrastive_energy\"), cal240_touched_before_pure_cert (false), fitted_heads_parameters_unchanged\
    \ (true), test300_labels_accessed (false), test300_label_access_count (0), fitted_heads_reference, full_prediction_reference,\
    \ prediction_seal_reference, pure_cal240_primary_first_fst_cp_summary, multialpha_monotonicity_summary, hgcrc_cal240_summary,\
    \ dscp_cal240_summary, csa_cal240_summary, clift_cal240_summary, eclosure_cal240_summary, lane_a_cal240_summary, rows,\
    \ per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9958_v840_mmlupro_prospective_energy.py --date {date}. Do NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9959-mmlupro-shifted-self-learning
  title: 'Exp9959: Run TAUTOLOGY-clean cross-domain FR-11 shifted continuous self-learning (V833 PRMBench reasoning prior
    vs V838 NLI-FEVER factual prior -> MMLU-Pro 8-domain STREAM360, 12 delayed blocks of 30) with KAN-CL (2605.12306), Corrupted-Feedback
    OCP diagnostic shadow (Wang et al. May 2026), real E2E-020 exit-73 crash recovery (0.0 diff), and non-interfering V840
    + V839-V825 shadows'
  phase: 3
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9959_v840_mmlupro_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9957-mmlupro-admission
    artifact_field: mmlupro_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9952-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nRun TAUTOLOGY-clean causal delayed-block FR-11 shifted continuous self-learning across MMLU-Pro's 8-domain\
    \ STREAM360 (12 blocks of 30, test300_label_access_count=0), pitting V833 PRMBench reasoning warm-start (Exp9868) against\
    \ V838 NLI-FEVER factual warm-start (Exp9933) with matched online probability control, KAN-CL (2605.12306), a non-interfering\
    \ Corrupted-Feedback OCP diagnostic shadow (Wang et al. May 2026), real fresh-subprocess E2E-020 exit-73 crash recovery\
    \ (0.0 diff), and non-interfering V840 + V839-V825 shadows.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/nlifever_shifted_self_learning_9934.py\
    \ (READ-ONLY passed V838 reference)\n- scripts/experiments/experiment_9934_v838_nlifever_shifted_self_learning.py (READ-ONLY)\n\
    - tests/python/test_v838_nlifever_shifted_self_learning_9934.py (READ-ONLY)\n- results/experiment_9957_v840_mmlupro_admission.json,\
    \ results/experiment_9868_v833_prmbench_prospective_energy.json, and results/experiment_9933_v838_nlifever_prospective_energy.json\n\
    \nTASK:\nImplement and run TAUTOLOGY-clean cross-domain FR-11 shifted self-learning in new V840-owned files only (zero\
    \ import of Exp9958 \u2014 own cohort/decision helpers locally).\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-shifted-self-learning-9959/spec.md\n\
    \   - python/carnot/reporting/mmlupro_shifted_self_learning_9959.py\n   - scripts/experiments/experiment_9959_v840_mmlupro_shifted_self_learning.py\n\
    \   - tests/python/test_v840_mmlupro_shifted_self_learning_9959.py\n2. Run causal delayed-block online adaptation across\
    \ 12 blocks of 30 (predict block t strictly before seeing block t labels; test300_label_access_count=0), comparing PRMBench\
    \ vs NLI-FEVER warm-starts, adaptive_localized_energy, adaptive_probability_length_rich, adaptive_kan_cl_refit (2605.12306),\
    \ and frozen priors.\n3. Execute real fresh-subprocess E2E-020 exit-73 recovery (exit73_recovery_error==0.0), run Corrupted-Feedback\
    \ OCP (May 2026) + V839-V825 diagnostic shadows, keep only top-level label_access_count=360 (nest stream_schedule for\
    \ TAUTOLOGY safety), and seal online predictions.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone\
    \ creates or changes. Those checks include every existing test that imports a changed module. If there is nothing to check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_shifted_self_learning_9959.py,\
    \ experiment_9959_v840_mmlupro_shifted_self_learning.py, and test_v840_mmlupro_shifted_self_learning_9959.py in chunks\
    \ <=200 lines with flushed progress lines.\n3. Print flushed progress lines after each 3-block checkpoint, after E2E-020\
    \ exit-73 crash recovery, and after sealing.\n4. Run all owned gating checks (pytest 100.0 percent coverage, AST importer\
    \ check confirming zero Exp9958 import, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified\
    \ adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress lines before and after each\
    \ check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9959_v840_mmlupro_shifted_self_learning.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9959), task_id (\"exp9959-mmlupro-shifted-self-learning\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_mmlupro_shifted_learning\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]),\
    \ target_model (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9959),\
    \ reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict:\
    \ complete_positive_v840_mmlupro_shifted_learning or complete_null_v840_mmlupro_shifted_learning or complete_disqualified_v840_mmlupro_shifted_learning.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- mmlupro_online_predictions_ready_score: integer\
    \ 0/1.\n- label_access_count (360), test300_label_access_count (0), exit73_recovery_error (0.0), stream_schedule, warm_start_comparison_summary,\
    \ kan_cl_summary, corrupted_feedback_ocp_shadow_summary, shadows_summary, online_prediction_reference, online_seal_reference,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9959_v840_mmlupro_shifted_self_learning.py --date {date}. Do NOT push. Do NOT modify\
    \ scripts/research_conductor.py."
- id: exp9960-mmlupro-decision-audit
  title: 'Exp9960: Execute one-shot sealed MMLU-Pro TEST300 audit (N=300, 10k bootstrap, seed=9940): Expert-Domain GAP-ORACLE-DISTINCT,
    symmetric semantic_residual_energy vs semantic_residual_prob_control, touckan_energy vs kan_tsl_energy, 10-source transfer
    reasoning-vs-factual contrast, 8-domain breakdown, Pure-CAL240 alpha=0.10 FST-CP + Multi-Alpha Monotonicity + HG-CRC/DS-CP/CSA/CLIFT/e-Closure,
    and shifted online learning'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9960_v840_mmlupro_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9957-mmlupro-admission
    artifact_field: mmlupro_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9958-mmlupro-prospective-energy
    artifact_field: mmlupro_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9959-mmlupro-shifted-self-learning
    artifact_field: mmlupro_online_predictions_ready_score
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
  prompt: "CONTEXT:\nAuthenticate Exp9958 static/transfer seals and Exp9959 online seals BEFORE opening retained Exp9940's\
    \ evaluator_labels.json (sha256:4453cc1773b690ef806c2e21c1e0c15381615c0ca56cbda8116d113ac4e264b7) once on sealed TEST300\
    \ (N=300, 10,000 paired bootstrap draws, seed=9940, verifier_is_oracle=false). Audit Expert-Domain GAP-ORACLE-DISTINCT\
    \ (localized_contrastive_energy vs probability_length_rich), symmetric semantic_residual_energy vs semantic_residual_prob_control,\
    \ touckan_energy vs kan_tsl_energy, 10-source transfer (PRMBench reasoning vs NLI-FEVER factual), 8-domain breakdown,\
    \ Pure-CAL240 alpha=0.10 FST-CP + Multi-Alpha Monotonicity + HG-CRC/DS-CP/CSA/CLIFT/e-Closure, and shifted online learning.\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/nlifever_decision_audit_9935.py (READ-ONLY passed V838 reference)\n\
    - scripts/experiments/experiment_9935_v838_nlifever_decision_audit.py (READ-ONLY)\n- tests/python/test_v838_nlifever_decision_audit_9935.py\
    \ (READ-ONLY)\n- results/experiment_9957_v840_mmlupro_admission.json, results/experiment_9958_v840_mmlupro_prospective_energy.json,\
    \ and results/experiment_9959_v840_mmlupro_shifted_self_learning.json\n\nTASK:\nImplement and execute the one-shot sealed\
    \ MMLU-Pro TEST300 audit in new V840-owned files only.\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-decision-audit-9960/spec.md\n\
    \   - python/carnot/reporting/mmlupro_decision_audit_9960.py\n   - scripts/experiments/experiment_9960_v840_mmlupro_decision_audit.py\n\
    \   - tests/python/test_v840_mmlupro_decision_audit_9960.py\n2. Authenticate seals strictly BEFORE opening TEST300 labels\
    \ once (seals_authenticated_before_label_open=true, test300_label_open_count=1).\n3. Compute 10,000-draw paired bootstrap\
    \ CIs (seed=9940) across 300 TEST300 items, report honest verdict_class (prospective_energy_increment_score=1 iff primary\
    \ AUROC CI95 lower > 0 AND Brier CI95 lower > 0), and emit all 300 per-unit rows.\n\nVALIDATION GATE POLICY (operator\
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
    \nCONCRETE STEPS:\n1. Read EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n\
    2. Create spec.md and write mmlupro_decision_audit_9960.py, experiment_9960_v840_mmlupro_decision_audit.py, and test_v840_mmlupro_decision_audit_9960.py\
    \ in chunks <=200 lines with flushed progress lines.\n3. Print flushed progress lines after seal authentication, after\
    \ one-shot label open, after 10,000-draw bootstrap contrasts, and after 8-domain & Pure-CAL240 tables.\n4. Run all owned\
    \ gating checks (pytest 100.0 percent coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec\
    \ coverage, cold replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress\
    \ lines before and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9960_v840_mmlupro_decision_audit.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9960), task_id (\"exp9960-mmlupro-decision-audit\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_mmlupro_decision_audit\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (dict pinning Qwen3.8-27B metadata, inference_invoked false), generated_tokens (0), verifier_is_oracle (false), random_seed\
    \ (9940), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n-\
    \ honest_verdict: complete_positive_v840_mmlupro_decision_audit or complete_null_v840_mmlupro_decision_audit or complete_disqualified_v840_mmlupro_decision_audit.\n\
    - verdict_class: positive | null | disqualified | blocked | partial.\n- mmlupro_audit_complete_score: integer 0/1.\n-\
    \ prospective_energy_increment_score: integer 0/1.\n- independent_generalization_score: integer 0/1.\n- shifted_learning_signal_score:\
    \ integer 0/1.\n- pure_cal_primary_fst_certified_alpha01_score: integer 0/1.\n- seals_authenticated_before_label_open\
    \ (true), test300_label_open_count (1), test_sample_size (300), bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts,\
    \ semantic_residual_secondary_contrast, touckan_vs_kantsl_contrast, transfer_10source_metrics, reasoning_vs_factual_transfer_contrast,\
    \ online_arm_metrics, online_bootstrap_contrasts, per_domain_slices_8, pure_cal240_primary_first_fst_cp_test300, multialpha_monotonicity_test300,\
    \ pure_cal240_hgcrc_test300, pure_cal240_dscp_test300, pure_cal240_csa_test300, pure_cal240_clift_test300, pure_cal240_eclosure_test300,\
    \ lane_a_certification_test300, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9960_v840_mmlupro_decision_audit.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9961-mmlupro-complete-cost
  title: 'Exp9961: Benchmark qualified native flash_attn=True L_pad=512 complete-service cost on MMLU-Pro across 3 fresh GPU1
    processes (first 100 sealed TEST300 items, 0.0 drift, 100 percent native parity, unified verifier_check fixing V838 Exp9936
    & V839 Exp9942-Exp9944, controlled shared-prep A/B 0.0 diff, task-linked GPU telemetry & runner-entry phase spans), measure
    V840 overhead, and map 2026 HW/Rust leads'
  phase: 4
  track: efficiency
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9961_v840_mmlupro_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9952-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9958-mmlupro-prospective-energy
    artifact_field: mmlupro_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9959-mmlupro-shifted-self-learning
    artifact_field: mmlupro_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nResolve V838 Exp9936's false disqualification and fulfill Exp9951's native_cost_shared_prep continuation\
    \ condition under V840's unified verifier_check predicate. Benchmark 3 fresh GPU1 processes on the first 100 sealed MMLU-Pro\
    \ TEST300 items (600 live forwards, generated_tokens=0, test300_label_access_count=0) under retained Exp9774's gpu1_fa_fp32_nographs_nb512\
    \ runtime, including controlled shared-prep A/B (0.0 diff), task-linked GPU telemetry, runner-entry monotonic phase spans,\
    \ frozen-LLM Amdahl ceilings, V840 overhead, and 2026 external hardware/Rust leads (Duchstf/KANELE FPGA'26 Best Paper\
    \ on Zynq UltraScale+ MPSoC, 2512.18921, 2509.05937, 1M p-bit multi-FPGA DSIM, parallel inertia Ising, p-dits/p-ints,\
    \ wwillchen/ebr, srigas/jaxKAN, VlaDexa/burn-efficient-kan, Extropic Z1/THRML, Logical Intelligence Kona/Aleph; zero local\
    \ speedup claims).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/nlifever_complete_cost_9936.py (READ-ONLY\
    \ V838 reference \u2014 replace verifier_check with unified V840 predicate)\n- python/carnot/reporting/tool_complete_cost_9923.py\
    \ (READ-ONLY passed V837 reference)\n- scripts/experiments/experiment_9936_v838_nlifever_complete_cost.py (READ-ONLY)\n\
    - results/experiment_9774_v826_pad512_runtime_determinism.json, results/experiment_9958_v840_mmlupro_prospective_energy.json,\
    \ and results/experiment_9959_v840_mmlupro_shifted_self_learning.json\n\nTASK:\nImplement and execute the qualified MMLU-Pro\
    \ complete-service cost benchmark in new V840-owned files only.\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-mmlupro-complete-cost-9961/spec.md\n\
    \   - python/carnot/reporting/mmlupro_complete_cost_9961.py\n   - scripts/experiments/experiment_9961_v840_mmlupro_complete_cost.py\n\
    \   - tests/python/test_v840_mmlupro_complete_cost_9961.py\n2. Run 3 fresh GPU1 processes (exclusive GpuLease, CUDA_VISIBLE_DEVICES=1)\
    \ on the first 100 sealed MMLU-Pro TEST300 items (600 live forwards, generated_tokens=0, test300_label_access_count=0),\
    \ proving max_cross_process_prob_diff == 0.0, native_decision_parity_rate == 1.0, and controlled shared-prep A/B prep_reuse_max_abs_diff\
    \ == 0.0 (descriptive measurement only).\n3. Record task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1,\
    \ runner_selection=\"single_gpu_leased_gpu1\", runner-entry monotonic phase_timings_s, frozen-LLM Amdahl ceilings, V840\
    \ overhead, and external_hardware_operation_map.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy\
    \ overrides any conflicting instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts,\
    \ including contract_ready_score and every other *_ready_score, depend only on checks of the code that this milestone\
    \ creates or changes. Those checks include every existing test that imports a changed module. If there is nothing to check,\
    \ or a check did not run, the gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide\
    \ suites) are a repository health run. Run it after the gating checks, with a time limit. The artifact field health_run\
    \ is required: record what ran, and every failure and timeout. A health run result never changes a gate, a verdict, or\
    \ a score.\n3. Wall-clock timing (tick latency, test duration, shard duration) is a reported measurement. It is never\
    \ part of pass or fail, and new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a\
    \ gate. Process safety timeouts and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy\
    \ = current_milestone_only_v1 in every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE\
    \ TO READ FIRST files and print a flushed progress line before and after reading.\n2. Create spec.md and write mmlupro_complete_cost_9961.py,\
    \ experiment_9961_v840_mmlupro_complete_cost.py, and test_v840_mmlupro_complete_cost_9961.py in chunks <=200 lines with\
    \ flushed progress lines.\n3. Print flushed progress lines before/after each of the 3 fresh GPU1 processes, every 25 items\
    \ inside each process, and after shared-prep A/B and overhead benchmarks.\n4. Run all owned gating checks (pytest 100.0\
    \ percent coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified\
    \ adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress lines before and after each\
    \ check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9961_v840_mmlupro_complete_cost.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9961), task_id (\"exp9961-mmlupro-complete-cost\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"live_gpu_gguf_qwen38_27b_pad512_service_cost\"), inference_substrate_class (\"model_load_no_generation\"), MODEL_SPECS\
    \ ([\"unsloth/Qwen3.8-27B-GGUF\"]), target_model (dict pinning Qwen3.8-27B GGUF sha256, flash_attn true), generated_tokens\
    \ (0), verifier_is_oracle (false), random_seed (9961), reproducibility_checksum, methodology, runner_identity, phase_timings_s,\
    \ phase_timing_basis, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection (\"single_gpu_leased_gpu1\"\
    ), health_run.\n- honest_verdict: complete_positive_v840_mmlupro_complete_cost or complete_disqualified_v840_mmlupro_complete_cost.\n\
    - verdict_class: positive | disqualified | blocked | null | partial.\n- service_cost_ready_score: integer 0/1.\n- adaptation_cost_ready_score:\
    \ integer 0/1.\n- cost_inventory_ready_score: integer 0/1.\n- process_count (3), total_live_forwards (600), test300_label_access_count\
    \ (0), max_cross_process_prob_diff (0.0), native_decision_parity_rate (1.0), native_max_abs_prob_diff, prep_reuse_ab_summary,\
    \ prep_reuse_max_abs_diff (0.0), cold_model_load_timings_s, persistent_model_amortization_summary, amdahl_ceiling_summary,\
    \ adaptation_guard_overhead, external_hardware_operation_map, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9961_v840_mmlupro_complete_cost.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9962-mmlupro-rust-parity
  title: 'Exp9962: Implement TAUTOLOGY-clean zero-unsafe pure-Rust MMLU-Pro 21-head item scorer (incl. semantic_residual_energy,
    touckan_energy [2610.29909] & 10-source transfer) and Pure-CAL240 FST-CP/8-Domain HG-CRC/DS-CP/CSA/CLIFT/e-Closure lanes
    in crates/carnot-core/src/bin/contrastive_energy_9962.rs proving <=1e-12 float64 parity across all 900 items with runner-entry
    phase profiling'
  phase: 4
  track: production
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9962_v840_mmlupro_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9957-mmlupro-admission
    artifact_field: mmlupro_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9958-mmlupro-prospective-energy
    artifact_field: mmlupro_static_predictions_ready_score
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
  prompt: "CONTEXT:\nDeliver FR-05/FR-08/NFR-01/NFR-02 zero-unsafe pure-Rust production parity for all 21 V840 MMLU-Pro item\
    \ heads (including semantic_residual_energy, touckan_energy [2610.29909], and 11 zero-shot transfer heads) and all Pure-CAL240\
    \ lanes across all 900 admitted MMLU-Pro items with zero label access.\n\nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_9937.rs\
    \ (READ-ONLY passed V838 pure-Rust reference)\n- python/carnot/reporting/nlifever_rust_parity_9937.py (READ-ONLY passed\
    \ V838 reference)\n- scripts/experiments/experiment_9937_v838_nlifever_rust_parity.py (READ-ONLY)\n- results/experiment_9957_v840_mmlupro_admission.json\
    \ and results/experiment_9958_v840_mmlupro_prospective_energy.json\n\nTASK:\nImplement zero-unsafe pure-Rust parity in\
    \ new V840-owned files only (never modify pre-existing Rust/Python files).\n1. Create ONLY new V840-owned files:\n   -\
    \ openspec/capabilities/v840-mmlupro-rust-parity-9962/spec.md\n   - crates/carnot-core/src/bin/contrastive_energy_9962.rs\n\
    \   - python/carnot/reporting/mmlupro_rust_parity_9962.py\n   - scripts/experiments/experiment_9962_v840_mmlupro_rust_parity.py\n\
    \   - tests/python/test_v840_mmlupro_rust_parity_9962.py\n2. Build and test contrastive_energy_9962.rs with #![forbid(unsafe_code)]\
    \ via cargo build --release, cargo test, and cargo clippy -- -D warnings.\n3. Score all 900 admitted MMLU-Pro items (zero\
    \ label access) across all 21 heads and Pure-CAL240 lanes, proving max_abs_prob_diff_all_heads <= 1e-12 and decision_agreement_rate\
    \ == 1.0 (single top-level max_abs_prob_diff_all_heads + nested parity_breakdown for TAUTOLOGY safety).\n\nVALIDATION\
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
    \ a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE TO READ FIRST files and print a flushed progress line before\
    \ and after reading.\n2. Create spec.md and write contrastive_energy_9962.rs, mmlupro_rust_parity_9962.py, experiment_9962_v840_mmlupro_rust_parity.py,\
    \ and test_v840_mmlupro_rust_parity_9962.py in chunks <=200 lines with flushed progress lines.\n3. Run cargo build/test/clippy\
    \ and the 900-item parity verification, printing flushed progress lines before/after.\n4. Run all owned gating checks\
    \ (pytest 100.0 percent coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold\
    \ replay, unified adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress lines before\
    \ and after each check.\n5. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9962_v840_mmlupro_rust_parity.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9962), task_id (\"exp9962-mmlupro-rust-parity\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_mmlupro_rust_parity\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model\
    \ (\"not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9962), reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, health_run.\n- honest_verdict: complete_positive_v840_mmlupro_rust_parity\
    \ or complete_disqualified_v840_mmlupro_rust_parity.\n- verdict_class: positive | disqualified | blocked | null | partial.\n\
    - mmlupro_rust_parity_ready_score: integer 0/1.\n- item_count (900), head_count (21), unsafe_block_count (0), max_abs_prob_diff_all_heads,\
    \ decision_agreement_rate, observed_speedup_ratio, parity_breakdown, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\
    \nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9962_v840_mmlupro_rust_parity.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9963-eleven-benchmark-regime-synthesis
  title: 'Exp9963: Execute SHA256-authenticated 11-benchmark cross-domain regime synthesis (V828-V840, N=3,200 sealed TEST
    items under identical Exp9774 Qwen3.8-27B L_pad=512 runtime): DerSimonian-Laird random-effects pooled energy vs probability
    contrast, Mycelium provenance/typology stratification, 11-regime transfer matrix, and leave-one-benchmark-out sensitivity
    (zero re-fitting, zero label peeking)'
  phase: 4
  track: reporting
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9952-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9960-mmlupro-decision-audit
    artifact_field: mmlupro_audit_complete_score
    op: ==
    value: 1
  prompt: "CONTEXT:\nRetaining passed Exp9940 freed a Phase 4 slot in V840. With Exp9960 completing TIGER-Lab/MMLU-Pro, Carnot\
    \ holds 11 complete prospectively sealed benchmarks (N=3,200 held-out TEST items) evaluated under the identical frozen\
    \ unsloth/Qwen3.8-27B-GGUF L_pad=512 runtime (Exp9774). Anchored by Mycelium (HF Papers 2026) and the November 7 oracle-distinct\
    \ north star, Exp9963 performs a read-only, SHA256-authenticated meta-synthesis across all 11 sealed benchmark audit artifacts\
    \ \u2014 characterizing quantitatively where localized_contrastive_energy beats probability_length_rich, where it ties\
    \ or loses, and how cross-domain transfer and shifted self-learning behave across regimes, with zero cherry-picking and\
    \ zero re-fitting.\nTen pinned prior sealed audit artifacts on disk (plus live Exp9960):\n- V828 HaluEval/general: results/experiment_9801_v828_prospective_decision_audit.json\
    \ (sha256:d9a03647b237688accbd0da6f7aafea4843a5454d1d6e73e71945de1364bd18b)\n- V829 HaluEval/dialogue: results/experiment_9814_v829_dialogue_decision_audit.json\
    \ (sha256:6845536f6f94ca60e9421fec0cd036cd6604843aa841eb6a5a7adaec438b7051)\n- V830 HaluEval/qa: results/experiment_9827_v830_qa_decision_audit.json\
    \ (sha256:2fea4664c8e3977687a2273e4432ebfaca21d87aaf552e7a813c442dac04cf33)\n- V831 FEVER Gold Evidence: results/experiment_9840_v831_fever_decision_audit.json\
    \ (sha256:ce631ce638c176cc8d229783f371ca55e6632f01a63c6fd68c461200c5bee31e)\n- V833 PRMBench_Preview: results/experiment_9870_v833_prmbench_decision_audit.json\
    \ (sha256:0484caec66b71e6d40a967720f30b564bed8b007876136ec8753916f089d6b82)\n- V834 GSM-Plus: results/experiment_9883_v834_gsmplus_decision_audit.json\
    \ (sha256:114593696a271696eae40c8eff8128f9e43bcd6fbc8284f6c31bd0486ca059d9)\n- V835 HaluEval/summarization: results/experiment_9896_v835_summ_decision_audit.json\
    \ (sha256:e11c10b092e26a49e9eb4345e63f6e2ac74a0417075a93b119e22b8c3102a99b)\n- V836 lettucedetect-readme: results/experiment_9909_v836_readme_decision_audit.json\
    \ (sha256:1dcf88e146c86fe9e0fd820a3e352bfee44ac6688c4e41c0924bc2c12897f8c2)\n- V837 lettucedetect-tool-output: results/experiment_9922_v837_tool_decision_audit.json\
    \ (sha256:b4df0e1c1110b5e7eb7b202b6fbb0c1970ea153eaa5cf4f5e445361942e9febd)\n- V838 pietrolesci/nli_fever: results/experiment_9935_v838_nlifever_decision_audit.json\
    \ (sha256:aa971483cf7503cdbcdcfc04f38ba9bcbd4da2585237e95a5d89f829b9b8e98a)\n- V840 TIGER-Lab/MMLU-Pro: results/experiment_9960_v840_mmlupro_decision_audit.json\
    \ (live upstream)\n\nEXISTING CODE TO READ FIRST:\n- results/experiment_9896_v835_summ_decision_audit.json (schema reference\
    \ for V835 win)\n- results/experiment_9935_v838_nlifever_decision_audit.json (schema reference for V838 null)\n- results/experiment_9960_v840_mmlupro_decision_audit.json\
    \ (live 11th sealed benchmark)\n\nTASK:\nBuild and execute the SHA256-authenticated 11-benchmark cross-domain regime synthesis\
    \ in new V840-owned files only.\n1. Create ONLY new V840-owned files:\n   - openspec/capabilities/v840-eleven-benchmark-regime-synthesis-9963/spec.md\n\
    \   - python/carnot/reporting/eleven_benchmark_regime_synthesis_9963.py\n   - scripts/experiments/experiment_9963_v840_eleven_benchmark_regime_synthesis.py\n\
    \   - tests/python/test_v840_eleven_benchmark_regime_synthesis_9963.py\n2. SHA256-authenticate all 10 pinned prior audit\
    \ JSONs plus Exp9960 read-only (zero re-fitting, zero raw vault reads, label_access_count=0). Extract exact AUROC, Brier,\
    \ paired bootstrap CI95, online shifted learning delta, Pure-CAL FST-CP alpha=0.10/0.20 certification, and zero-shot cross-domain\
    \ transfer scores.\n3. Compute: (a) 11 exact per-benchmark rows; (b) DerSimonian-Laird random-effects pooled AUROC & Brier\
    \ deltas (tau2, I2, CI95) overall and stratified by Mycelium typology (grounded long-form synthesis vs grounded short\
    \ QA/claim vs math/step reasoning vs non-executable expert MC vs open-domain ungrounded); (c) leave-one-benchmark-out\
    \ sensitivity; and (d) cross-domain transfer matrix. Set verdict_class='positive' ONLY if pooled random-effects CI95 lower\
    \ > 0 on BOTH AUROC and Brier; otherwise 'null' (never cherry-pick a single win as universal).\n\nVALIDATION GATE POLICY\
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
    \nCONCRETE STEPS:\n1. Read EXISTING CODE TO READ FIRST files and print a flushed progress line before and after reading.\n\
    2. Create spec.md and write eleven_benchmark_regime_synthesis_9963.py, experiment_9963_v840_eleven_benchmark_regime_synthesis.py,\
    \ and test_v840_eleven_benchmark_regime_synthesis_9963.py in chunks <=200 lines with flushed progress lines.\n3. Print\
    \ flushed progress lines after authenticating all 11 audits, computing DerSimonian-Laird meta-analysis and leave-one-out\
    \ sensitivity, and building the transfer matrix.\n4. Run all owned gating checks (pytest 100.0 percent coverage, AST importer\
    \ check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial_verify --json,\
    \ verdict_row_consistency_lint --strict) with flushed progress lines before and after each check.\n5. Run the time-limited\
    \ post-gate health_run (affects_gate=false), publish results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9963), task_id (\"exp9963-eleven-benchmark-regime-synthesis\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_eleven_benchmark_regime_synthesis\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS\
    \ ([]), target_model (dict pinning Qwen3.8-27B metadata, inference_invoked false), generated_tokens (0), verifier_is_oracle\
    \ (false), random_seed (9963), reproducibility_checksum, methodology, runner_identity, phase_timings_s, phase_timing_basis,\
    \ health_run.\n- honest_verdict: complete_positive_v840_eleven_benchmark_regime_synthesis or complete_null_v840_eleven_benchmark_regime_synthesis\
    \ or complete_disqualified_v840_eleven_benchmark_regime_synthesis.\n- verdict_class: positive | null | disqualified |\
    \ blocked | partial.\n- eleven_benchmark_synthesis_ready_score: integer 0/1.\n- benchmark_count (11), total_sealed_test_items\
    \ (3200), label_access_count (0), authenticated_audit_references, pooled_random_effects_summary, mycelium_regime_stratification,\
    \ leave_one_benchmark_out_summary, transfer_matrix_summary, online_learning_regime_summary, conformal_certification_regime_summary,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9963_v840_eleven_benchmark_regime_synthesis.py --date {date}. Do NOT push. Do NOT\
    \ modify scripts/research_conductor.py."
  prior_failures:
  - experiment_id: exp5708-sota-exact-constraint-canary
    verdict: 'blocked: parse_failures'
    addressed_by: Title-token overlap only (Qwen3.8-27B/runtime). Exp5708 was a live-generation constraint canary; Exp9963
      is a pure-CPU, read-only, SHA256-authenticated meta-synthesis over 11 published sealed V828-V840 decision audit JSONs
      with no_model_load, zero parsing of free-form LLM generations, and current_milestone_only_v1 gating.
    retire_if_same_verdict: true
  - experiment_id: exp5711-arc-relational-goal-energy-live-qualification
    verdict: 'complete: relational_goal_energy_live_route_qualified_no_solve_claim'
    addressed_by: Title-token overlap only (energy/runtime). Exp5711 qualified an ARC live route; Exp9963 executes a non-ARC
      DerSimonian-Laird random-effects meta-analysis and Mycelium regime stratification over 11 sealed V828-V840 benchmarks
      (N=3,200 TEST items) with zero re-fitting and zero label access.
    retire_if_same_verdict: true
- id: exp9964-capstone
  title: 'Exp9964: Unconditionally reconcile all 13 V840 outcomes (Exp9952-Exp9964), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V839 lineage read-only, integrate Exp9963''s 11-benchmark regime synthesis, profile runner-entry
    reconciliation phase spans & cached manifest parsing, explicitly assert milestone==2026.12.840 & task_id identity on every
    row, and freeze honest continuation boundaries for V841 under current_milestone_only_v1'
  phase: 4
  track: reporting
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.840
  deliverable: results/experiment_9964_v840_capstone.json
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
  prompt: "CONTEXT:\nUnconditionally authenticate and reconcile all 13 V840 (2026.12.840) experiment slots (Exp9952-Exp9964),\
    \ preserving V789-V839 lineage read-only with rollover-safe authentication, recomputing stable G1-G4 via scripts/publication_gate.py\
    \ --json (never using deprecated publication_blocker_count), integrating Exp9963's 11-benchmark cross-domain regime synthesis,\
    \ enforcing <10 MB primary JSON via hashed sidecars, and freezing honest continuation boundaries for V841.\n\nEXISTING\
    \ CODE TO READ FIRST:\n- python/carnot/reporting/v839_capstone.py (READ-ONLY passed V839 reference)\n- python/carnot/reporting/v839_capstone_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9951_v839_capstone.py (READ-ONLY)\n- openspec/change-proposals/v839-capstone-inputs.json\
    \ (READ-ONLY)\n- results/experiment_9952_v840_contract.json through results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json\n\
    \nTASK:\nImplement and run unconditional 13-outcome V840 capstone reconciliation in new V840-owned files only.\n1. Create\
    \ ONLY new V840-owned files:\n   - openspec/capabilities/v840-capstone-9964/spec.md\n   - openspec/change-proposals/v840-capstone-inputs.json\n\
    \   - python/carnot/reporting/v840_capstone_evidence.py\n   - python/carnot/reporting/v840_capstone.py\n   - scripts/experiments/experiment_9964_v840_capstone.py\n\
    \   - tests/python/test_v840_capstone_9964.py\n2. Authenticate all 12 upstream V840 artifacts unconditionally (recording\
    \ blocked/null/disqualified producers honestly without overclaiming). Assert milestone == \"2026.12.840\" and exact task_id\
    \ identity on every row (identity_issues == []).\n3. Recompute stable G1-G4 via scripts/publication_gate.py --json (emit\
    \ g1..g4, paper_ready, unmet_gates; separate administrative reconciliation from current_science_paper_ready). Preserve\
    \ V789-V839 lineage read-only (historical_lineage_count == 51).\n4. Emit runner-entry append-only monotonic phase_timings_s,\
    \ cached_manifest_profile, compact hashed sidecars (<10 MB primary JSON), eleven_benchmark_synthesis_summary, and honest\
    \ V841 continuation_decisions.\n\nVALIDATION GATE POLICY (operator decision 2026-11-30). This policy overrides any conflicting\
    \ instruction in this task, in a prior milestone, or in a reused module.\n1. Gates and verdicts, including contract_ready_score\
    \ and every other *_ready_score, depend only on checks of the code that this milestone creates or changes. Those checks\
    \ include every existing test that imports a changed module. If there is nothing to check, or a check did not run, the\
    \ gate fails.\n2. Older milestone tests (direct consumer shards, historical shards, repository-wide suites) are a repository\
    \ health run. Run it after the gating checks, with a time limit. The artifact field health_run is required: record what\
    \ ran, and every failure and timeout. A health run result never changes a gate, a verdict, or a score.\n3. Wall-clock\
    \ timing (tick latency, test duration, shard duration) is a reported measurement. It is never part of pass or fail, and\
    \ new tests do not assert it. Exception: the external Victris 1000 ms reply budget remains a gate. Process safety timeouts\
    \ and artifact fabrication checks (such as minimum duration) remain.\n4. Put gate_policy = current_milestone_only_v1 in\
    \ every artifact that reports a readiness score.\n\nCONCRETE STEPS:\n1. Read EXISTING CODE TO READ FIRST files and print\
    \ a flushed progress line before and after reading.\n2. Create spec.md and v840-capstone-inputs.json with flushed progress\
    \ lines.\n3. Write v840_capstone_evidence.py, v840_capstone.py, experiment_9964_v840_capstone.py, and test_v840_capstone_9964.py\
    \ in chunks <=200 lines with flushed progress lines.\n4. Authenticate all 12 upstream V840 artifacts, run scripts/publication_gate.py\
    \ --json, and build compact sidecars with flushed progress lines between phases.\n5. Run all owned gating checks (pytest\
    \ 100.0 percent coverage, AST importer check, ruff check, ruff format --check, mypy --strict, spec coverage, cold replay,\
    \ unified adversarial_verify --json, verdict_row_consistency_lint --strict) with flushed progress lines before and after\
    \ each check.\n6. Run the time-limited post-gate health_run (affects_gate=false), publish results/experiment_9964_v840_capstone.json,\
    \ and print a final flushed summary.\n- Emit a flushed progress line (`print(..., flush=True)`) at EVERY phase boundary,\
    \ before and after every minute-scale call (model load, inference, subprocess, benchmark, test suite), and inside long\
    \ loops (at least once every 60s) so no silence gap ever approaches 600s.\n- Write any file over 200 lines in chunks of\
    \ at most 200 lines with a flushed progress message between tool calls.\n- Stop measurement by 3300s, reserving 1200s\
    \ for verification and 300s for publication within the 4800s hard cap.\n- Include owned unit tests explicitly asserting:\
    \ (a) artifact milestone == \"2026.12.840\", exact task_id, and exact integer experiment_id; and (b) verifier_check passes\
    \ on clean (max_severity=-1, exit_code=0, flags=[]), passes on info-only (max_severity=0, exit_code=1, severity='info'),\
    \ and fails closed on warning (max_severity=1) and critical (max_severity=2), BEFORE publishing the canonical deliverable\
    \ JSON.\n- Initialize the execution phase clock strictly at runner entry (never backdating to a pre-run agent file) and\
    \ record append-only disjoint monotonic phase_timings_s spans (never relying on disk mtime).\n- Run owned pytest with\
    \ 100.0 percent statement coverage (zero exclusions), ruff check, ruff format --check, mypy --strict, scripts/check_spec_coverage.py,\
    \ outside-checkout cold replay, scripts/adversarial_verify.py --json using the unified V840 predicate: PASS iff (not timed_out)\
    \ and exit_code in (0, 1) and len(reports) >= 1 and all(bool(r.get('loaded')) and int(r.get('max_severity', 99)) <= 0\
    \ and all(f.get('severity') == 'info' for f in r.get('flags', [])) for r in reports) (so warning_count == 0 and critical_count\
    \ == 0; accepts BOTH clean flag_count == 0 with max_severity == -1 / exit_code == 0 [fixing V838 Exp9936] AND info-only\
    \ max_severity == 0 / exit_code == 1 on bit-exact spot_check_max_abs_logit_error == 0.0 [fixing V839 Exp9942-Exp9944],\
    \ while failing closed on warning/critical/crash/timeout), and scripts/verdict_row_consistency_lint.py --strict BEFORE\
    \ publishing the canonical deliverable JSON.\n- Run a time-limited post-gate health_run (affects_gate=false) recording\
    \ ran, passed, failed, timeouts, and wall_time_s.\n\nREQUIRED ARTIFACT FIELDS:\n- experiment_id (9964), task_id (\"exp9964-capstone\"\
    ), milestone (\"2026.12.840\"), run_date, duration_s, gate_policy (\"current_milestone_only_v1\"), inference_substrate\
    \ (\"no_model_load_v840_capstone\"), inference_substrate_class (\"no_model_load\"), MODEL_SPECS ([]), target_model (\"\
    not_applicable_no_model_load\"), generated_tokens (0), verifier_is_oracle (false), random_seed (9964), reproducibility_checksum,\
    \ methodology, runner_identity, phase_timings_s, phase_timing_basis, cached_manifest_profile, health_run.\n- honest_verdict:\
    \ complete_positive_v840_reconciliation or complete_disqualified_v840_reconciliation.\n- verdict_class: positive | disqualified\
    \ | blocked | null | partial.\n- reconciliation_ready_score: integer 0/1.\n- paper_ready, current_science_paper_ready,\
    \ unmet_gates, g1, g2, g3, g4, identity_issues ([]), authentication_issues ([]), historical_lineage_count (51), mmlupro_cohort_and_shards_summary,\
    \ mmlupro_science_summary, shifted_learning_summary, mmlupro_cost_summary, mmlupro_rust_parity_summary, eleven_benchmark_synthesis_summary,\
    \ victris_summary, continuation_decisions, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun:\
    \ cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9964_v840_capstone.py --date\
    \ {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
