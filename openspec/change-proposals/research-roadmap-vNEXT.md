# Carnot Research Roadmap v842: V841 Retained Lineage & 11-Source Transfer Heads, Range-Checked All-Eligible-Official-Holdout lettucedetect-acl Authority (Fixing Exp9966 Brittle len==78 Check to Admit All 79 Measured Official Test Rows Across 840 Items, 78.85% >512 Tokens, Ground-Truth Spans), First L_pad=1024 Deterministic GPU1 Runtime Qualification, 3-Shard L_pad=1024 Logits & 840-Item Admission, Sealed TEST300 Long-Form GAP-ORACLE-DISTINCT + Token/Span Localization + 12-Benchmark Mycelium k=3 Meta-Update (N=3,500), Cross-Regime Shifted Self-Learning (Summ vs README -> ACL), Qualified Native L_pad=1024 Service Cost & Zero-Unsafe 22-Head Pure-Rust Parity, Fine-Grained Subphase Profiling, and Victris v43

**Milestone:** 2026.12.842
**Created:** 2026-12-08 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.12.841, complete (`experiments_completed=4` in `results/operational_retro_2026_12_841.json`, `sha256:154715af08daf29d0e08e6484918c26e8147c3f08cdacdbdc2987c51bb24e52f`, `25.8 min` total, zero adversarial warnings or criticals). `Exp9965` contract (`contract_ready_score=1`), `Exp9968` Victris `v42_exp9968` (`victris_v42_ready_score=1`, offline `null`, `max_tick_ms=0.6745`, external 1000 ms budget passed), and `Exp9978` capstone (`reconciliation_ready_score=1`, `paper_ready=true`, G1–G4 all `true`, `unmet_gates=[]`, `identity_issues=[]`) passed cleanly under `gate_policy = current_milestone_only_v1`. Forensic audit isolated one exact mechanical defect: `Exp9966` (`sha256:cfa800620672298f4abae8b258a10d004c9e3d9804d6add84412784f9b6485e8`) passed all 10 technical gates (`100.0%` owned coverage across `376/376` statements, `outside_checkout_cold_replay` exit `0`, zero warnings/criticals) and blocked solely because `acl_cohort_authority_9966.py:295` asserted exact equality `len(official) != 78` when the authenticated frozen `Qwen3.8-27B` tokenizer + corpus-bounded 12-word shingle filter measured **`79` eligible official `test-00000` rows** (one MORE clean row) and `903` total eligible unique-context rows (`448` faith, `455` hallu, `excluded_shingle_overlap_count=1`, `gt512_fraction=0.7885`, `answer_len_auroc=0.5366`, `ctx_len_auroc=0.5074`, `median_hallu_span_fraction=0.1433`). Because `Exp9966` materialized no `public_roster.json` and no evaluator vault, `lettucedetect-acl` remains completely unexposed, and `Exp9967` and `Exp9969`–`Exp9977` pre-gate blocked cleanly with zero wasted GPU time. V842 fixes `Exp9966` via the Range-Checked All-Eligible-Official-Holdout Rule in `Exp9980` (`75 <= len(official) <= 150`, admitting all `79` measured official test rows + `221` disjoint train rows into balanced `TEST300`, fresh `seed=9980`), qualifies Carnot's first `L_pad=1024` GPU1 runtime (`Exp9981`), advances Victris to `v43_exp9982` (`UP-OCP`, `OLCP`, `CPC`, `SHARS`, `Exp9982`), executes the full `lettucedetect-acl` `L_pad=1024` long-form item/span audit + 12-benchmark *Mycelium* `k=3` meta-update (`N=3,500`, `Exp9983`–`Exp9989`), closes qualified native `L_pad=1024` complete-service cost and zero-unsafe 22-head pure-Rust parity (`Exp9990`–`Exp9991`), adds fine-grained subphase profiling per V841 operational retro, and unconditionally reconciles all 14 outcomes (`Exp9992`).
**Execution contract:** Exactly **14 tasks, Exp9979 through Exp9992**, in the order below, across **four phases**. The full embedded YAML contract below equals `research-roadmap-next.yaml` byte for byte, including prompts, gates, and model metadata.

The [V841 preserved queue](research-roadmap-v841-queue-preserved-20261208.yaml) (`sha256:25ed2e2a23826826ccee6cd2dd22f209f59105b35ebf2ab121dd6549a7eb8ea2`) and [V841 preserved design](research-roadmap-v841-preserved-20261208.md) (`sha256:546dd6ff13604ddd76eb269f05a2640fd81e29fbe57788ccff5dde914e57e6c0`) are saved byte for byte alongside `openspec/change-proposals/v841-contract-inputs.json` (`sha256:83bd9fd27cc8c4024c3a9e460341471b1f80d68cca9e2da4f21795698ff7c9ec`), `openspec/change-proposals/v841-capstone-inputs.json` (`sha256:1c0015dc32808c8f5973ab6c23c29e09a5c227c065c59a097a7814e93cce2d6b`), `results/operational_retro_2026_12_841.json` (`sha256:154715af08daf29d0e08e6484918c26e8147c3f08cdacdbdc2987c51bb24e52f`), and all V841 artifacts (`Exp9965`–`Exp9978`). The active queue (`research-roadmap.yaml`), conductor (`scripts/research_conductor.py`), completion archive, and exclusion manifest stay unchanged.

## What V841 proved and why V842 advances the north star

| Experiment / Milestone | Observed outcome | What it does not establish |
|---|---|---|
| V841 Contract (`Exp9965`), Victris `v42` (`Exp9968`), & Capstone (`Exp9978`) | **CLEAN PASSES + ZERO WASTED GPU TIME:** `Exp9965` passed all 10 gates (`contract_ready_score=1`), `Exp9968` passed offline (`max_tick_ms=0.6745`, external 1000 ms budget met), `Exp9978` reconciled all 14 outcomes cleanly (`G1–G4` all `true`, `identity_issues=[]`), and `Exp9967`/`Exp9969`–`Exp9977` pre-gate skipped with zero GPU waste. | `Exp9967` (`L_pad=1024` runtime) and the `lettucedetect-acl` long-form scientific synthesis audit have not yet run. Also, `Exp9978` grouped `owned_tests`/`cold_replay`/`health_run` into one coarse `validation: 605.9s` bucket while `compute` took `0.0025s`. |
| V841 `lettucedetect-acl` Authority (`Exp9966`) | **10/10 TECHNICAL GATES PASSED; EXACT `79` VS `78` BUG ISOLATED:** Passed `owned_tests`, `ruff`, `format`, `mypy`, `spec_coverage`, `100.0%` coverage (`376/376`), `cold_replay`, `adversarial_verify`, and `strict_rows`. Measured `903` strictly unexposed unique-context items (`448` faith, `455` hallu; `79` official `test-00000` + `824` `train-00000`; `78.85%` >512 tokens; `answer_len_auroc=0.5366`). Blocked solely on brittle exact equality `len(official) != 78`, materializing zero roster/vault. | No `lettucedetect-acl` cohort is sealed yet. V842 `Exp9980` fixes this mechanically with the Range-Checked All-Eligible-Official-Holdout Rule (`75 <= len(official) <= 150`, algebraic class-pool feasibility, zero label-driven reselection). |
| V840 11-Benchmark Cross-Domain Regime Synthesis (`Exp9963`, `N=3,200`) | **REGIME LAW STILL OPEN AT `k=2`:** Pooled delta across 11 `L_pad=512` benchmarks is `-0.0073` AUROC (`CI95 [-0.0245, +0.0099]`). Only `grounded long-form synthesis` (`dialogue`, `summ`) is positive (`+0.0697` AUROC, `+0.0299` Brier), underpowered at `k=2` because `L_pad=512` excluded longer synthesis corpora. | Moving `grounded long-form synthesis` to `k=3` (`N=3,500`) requires `Exp9980` (sealed `lettucedetect-acl`), `Exp9981` (`L_pad=1024` GPU1 runtime), and `Exp9983`–`Exp9989` (non-HaluEval long-form audit + meta-update). |

## Three biggest gaps between current state and PRD

1. **FR-12 / North Star (Unblock `lettucedetect-acl`, Qualify `L_pad=1024` GPU1 Runtime, and Replicate/Falsify the Sole Positive *Mycelium* Regime `grounded long-form synthesis` at `k=3`, `N=3,500`):** `Exp9980` fixes `Exp9966`'s brittle `==78` check via the Range-Checked All-Eligible-Official-Holdout Rule (`79` measured eligible official test rows + `221` disjoint train rows in balanced `TEST300`, `TRAIN300/CAL240/TEST300`, `840` items, `78.85%` >512 tokens, `answer_len_auroc=0.5366`, zero label-driven reselection). `Exp9981` qualifies Carnot's first `L_pad=1024` deterministic GPU1 runtime (`gpu1_fa_fp32_nographs_nb1024`, `0/200` canary glitches, `0.0` pad/3-process/dual-pass parity, pooled CPU `r>=0.99`, explicit VRAM telemetry). `Exp9983`–`Exp9989` collect all 3 shards + UTF-8 byte-offset token traces, audit long-form item `GAP-ORACLE-DISTINCT` and ground-truth token/span localization (`CONCOR` `CGM`, Semantic/Spilled Energy, Yamada & Arase input-side predictability, `GURI` logit-margin stability, `SHARS` cumulative prefix drift, `TOUCKAN` vs `KAN-TSL`, `CiteGuard` Span-FDR), and update the SHA256-authenticated *Mycelium* meta-synthesis to 12 benchmarks (`k=3` long-form synthesis, `N=3,500`).
2. **FR-06 / FR-11 (Regime-vs-Family Cross-Domain Shifted Continuous Self-Learning `Summ` vs `README -> ACL` + Victris `v43_exp9982`):** `Exp9982` advances Victris from `v42_exp9968` to `v43_exp9982` with Universal-Portfolio Parameter-Free OCP (`UP-OCP`, Liu et al. Feb 2026), Online Localized Conformal Prediction (`OLCP`, Lai et al. May 2026), Conformal Policy Control (`CPC`, Stanton et al. Aug 2026), Streaming Prefix-Drift Hallucination Guard (`SHARS` 2026), and 43-generation Conformal Elo under the external 1000 ms reply gate only. `Exp9988` tests whether same-regime long-form warm-start (`V835 HaluEval/summarization`) beats same-family shorter warm-start (`V836 lettucedetect-readme`) on `lettucedetect-acl` `STREAM300` with `KAN-CL`, non-interfering `UP-OCP`/`OLCP`/Counterfactual IPW-OCP/Corrupted-Feedback OCP shadows, and real E2E-020 exit-73 recovery (`0.0` diff).
3. **FR-05 / FR-08 / NFR-01 / NFR-02 (Qualified Native `L_pad=1024` Service Cost, Zero-Unsafe 22-Head + Token/Span Pure-Rust Parity, and Fine-Grained Retro Profiling):** `Exp9990` qualifies native `L_pad=1024` complete-service cost across 3 fresh GPU1 processes (`0.0` drift, `100%` parity, direct-import strict-`mypy` clean, shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, updated 2026 external HW/Rust map including `KLIMA` `2501.07733`, GNN-SAT `2504.01173`/`2602.08745`, `2610.13368`, `2610.40522`, `KANELÉ`, Extropic `Z1`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`; zero local speedup claims). `Exp9991` proves TAUTOLOGY-clean zero-unsafe pure-Rust parity (`crates/carnot-core/src/bin/contrastive_energy_9991.rs`, `<=1e-12` across 840 items, 22 item heads, token/span heads, and all `Pure-CAL240` lanes, `0` unsafe). Every V842 task and `Exp9992` capstone emit fine-grained subphase monotonic spans (`launch`, `input_load`, `compute`, `owned_gates`, `cold_replay`, `artifact_gates`, `health_run`, `publication`) and explicit `task_timestamps` per V841 operational retro.

The November 7 north star stays the oracle-distinct verifier. ARC stays opportunistic and is not scheduled in V842. Generator weights stay frozen.

## Research recorded before experiment design

The V842 scan in [research-references.md](../../research-references.md) checks all eight primary arXiv topics and all six secondary channels on 2026-12-08 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| *Hallucination Span Detection with Input-Side Evidence Alignment* (Yamada & Arase, Aug 2026) | Anchors dual-pass token-predictability span localization (`delta_E_tok_t = E_cond_t - E_uncond_t`) on `lettucedetect-acl` in `Exp9983`–`Exp9989` and `Exp9991` | Frozen dual-pass logits only (`generated_tokens=0`); zero attention or hidden-state hooks |
| *Gray-Box Hallucination Detection with Token Identities (`GURI`, Goldshtein et al., Oct 2026)* & *SHARS / Streaming Long-CoT Prefix Drift (2026)* | Active prefix-drift guard in `Exp9982` (`v43_exp9982`); gray-box logit-margin stability and cumulative prefix-energy drift diagnostics on `lettucedetect-acl` in `Exp9986`–`Exp9989` | Zero extra GPU passes; `generated_tokens=0` in ACL scoring |
| *Universal-Portfolio Parameter-Free OCP (`UP-OCP`, Liu et al., Feb 2026)*, *Online Localized CP (`OLCP`, Lai et al., May 2026)*, & *Conformal Policy Control (`CPC`, Stanton et al., Aug 2026)* | Active controllers in `Exp9982` (`v43_exp9982`); non-interfering `UP-OCP`/`OLCP` diagnostic shadows in `Exp9988` shifted self-learning | External 1000 ms reply gate only in `Exp9982`; diagnostic shadows never alter confirmatory `Exp9988` online decisions |
| *Mycelium* & *Enoki* (HF Papers 2026), *CiteGuard* (ICML 2026), *Spilled Energy* (ICLR 2026), *Semantic Energy* (`2508.14496`), & *CONCOR CGM* (2026) | Anchors `Exp9989` 12-benchmark `k=3` `grounded long-form synthesis` meta-update (`N=3,500`), symmetric `CGM` contrast, and long-form `CiteGuard` Span-FDR | Zero re-fitting or cherry-picking over prior SHA256-authenticated audits |
| *KLIMA RCAM/Hopfield SAT* (`2501.07733`), *Neural SAT* (`2504.01173`, `2602.08745`), *Onsager FPGA Annealing* (`2610.13368`), *PUBO Versal FPGA* (`2610.40522`), *KANELÉ* (FPGA'26 Best Paper), `srigas/jaxKAN`, `stergiosba/kanx`, `VlaDexa/burn-efficient-kan`, `AndresCdo/kan-rust`, Extropic `Z1`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph` | External hardware/solver operation map in `Exp9990`; zero-unsafe pure-Rust production parity in `Exp9991` | External leads only; zero local FPGA, ASIC, RCAM, or TSU speedup claims; zero `unsafe` Rust |

## Architecture

```mermaid
flowchart TD
  O["Retained 12 passed assets: Exp9774 L_pad=512 runtime + 11 passed transfer head authorities (Exp9958 MMLU-Pro through Exp9799 general) + V841 lineage (Exp9965/Exp9968/Exp9978) + V840 Exp9963/Exp9964"]
  P["Validation Gate Policy (current_milestone_only_v1) + Range-Checked Official-Holdout Rule + Fine-Grained Subphase Profiling + First L_pad=1024 GPU1 Runtime + Mycelium k=3 Long-Form Synthesis"]
  C["Exp9979: V842 14-task contract, V780-V841 isolation, read-only historical_contract_inputs.py, retain 12 passed upstream assets + V841 lineage"]
  A["Exp9980: Seal 840 unexposed lettucedetect-acl long-form synthesis items (<=1024 tokens, all 79 measured official test rows + 221 train rows in TEST300, 78.85% >512, ground-truth spans)"]
  RT["Exp9981: Qualify first L_pad=1024 GPU1 runtime (gpu1_fa_fp32_nographs_nb1024, 0/200 canary, 0.0 parity/isolation, CPU r>=0.99, VRAM telemetry)"]
  V["Exp9982: Victris v43 UP-OCP, OLCP, CPC Safe-Policy Regulator, SHARS Prefix-Drift Guard, 43-Gen Conformal Elo"]
  SA["Exp9983: ACL Shard A (0:280, 560 GPU1 L_pad=1024 fwds, 28 raw .npy, UTF-8 token traces)"]
  SB["Exp9984: ACL Shard B (280:560, 560 GPU1 L_pad=1024 fwds, 28 raw .npy, UTF-8 token traces)"]
  SC["Exp9985: ACL Shard C (560:840, 560 GPU1 L_pad=1024 fwds, 28 raw .npy, UTF-8 token traces)"]
  M["Exp9986: Admit all 840 ACL items + 84-pair float64 recompute (<=1e-12) + CGM/Semantic/Spilled/CORTEX/GURI/SHARS features"]
  S["Exp9987: ACL 22 prospective item heads + token/span heads + Pure-CAL240 FST-CP/CiteGuard Span-FDR/HG-CRC/DS-CP/CSA/CLIFT/e-Closure"]
  L["Exp9988: TAUTOLOGY-clean cross-regime FR-11 self-learning (V835 Summ vs V836 README -> ACL STREAM300, KAN-CL, UP-OCP/OLCP/IPW-OCP shadows, E2E-020)"]
  E["Exp9989: One-shot sealed ACL TEST300 item & span audit (N=300, 10k bootstrap) + 12-benchmark Mycelium k=3 long-form synthesis meta-update (N=3,500)"]
  K["Exp9990: Qualified native L_pad=1024 ACL complete-service cost (3 GPU1 procs, 0.0 drift, strict-mypy clean, shared-prep A/B, GPU telemetry) + HW/Rust map"]
  R["Exp9991: TAUTOLOGY-clean zero-unsafe pure-Rust 22-head + token/span parity (<=1e-12 on 840 items, 0 unsafe)"]
  Z["Exp9992: Unconditional 14-outcome V842 capstone reconciliation (milestone==2026.12.842, G1-G4, V789-V841 lineage, fine-grained subphase profiling, V843 boundaries)"]
  P --> C
  O --> C
  C --> A
  C --> RT
  A --> RT
  RT --> SA
  RT --> SB
  RT --> SC
  A --> SA
  A --> SB
  A --> SC
  A --> M
  SA --> M
  SB --> M
  SC --> M
  M --> S --> E
  M --> L --> E
  C -. "static & 11-source transfer authorities" .-> S
  C -. "online & Summ/README authorities" .-> L
  RT --> K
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

Labels and character spans stay strictly outside model inputs. `Exp9980` seals `lettucedetect-acl` `TRAIN300/CAL240/TEST300` roles before evaluator vault materialization; `Exp9981`, `Exp9983`–`Exp9988`, `Exp9990`, and `Exp9991` keep `TEST300` labels and spans strictly unopened; and `Exp9989` opens `TEST300` labels and spans once after authenticating `Exp9987` and `Exp9988` seals. All five GPU tasks (`Exp9981`, `Exp9983`–`Exp9985`, `Exp9990`) run teacher-forced forward passes and generate zero tokens.

## Phase 1 — Read-Only V842 Contract, Range-Checked `lettucedetect-acl` Authority, First `L_pad=1024` GPU1 Runtime Qualification, and Victris v43 (`Exp9979`–`Exp9982`)

`Exp9979` qualifies the 14-task V842 (`2026.12.842`) contract, isolates V780–V841 data-driven in `v842-contract-inputs.json` without modifying `historical_contract_inputs.py`, directly retains all 12 passed upstream scientific assets (`Exp9774` `L_pad=512` runtime + all 11 passed transfer head authorities `Exp9958` through `Exp9799`) plus V841 passed lineage (`Exp9965`/`Exp9968`/`Exp9978`) and V840 `Exp9963`/`Exp9964` (keeping blocked `Exp9966` and disqualified `Exp9961` diagnostic-only), and enforces unified `verifier_check`, direct-import strict `mypy`, and fine-grained subphase profiling.

`Exp9980` resolves `Exp9966`'s brittle `len(official) != 78` check via the Range-Checked All-Eligible-Official-Holdout Rule (`75 <= len(official) <= 150`, algebraic class-pool feasibility, zero label-driven reselection), sealing `840` strictly unexposed unique-context span-labeled `lettucedetect-acl` items (`<=1024` tokens, all `79` measured official `test-00000` rows + `221` disjoint `train-00000` rows inside balanced `TEST300`, `TRAIN300/CAL240/TEST300`, `78.85%` >512 tokens, `answer_len_auroc=0.5366`, fresh `seed=9980`, sealed `TEST300` vault).

`Exp9981` qualifies Carnot's first `L_pad=1024` deterministic dual-pass GPU1 runtime (`gpu1_fa_fp32_nographs_nb1024`, `0/200` canary glitches, `0.0` pad/3-process/dual-pass isolation parity, pooled CPU `r>=0.99`, zero OOMs, explicit VRAM telemetry).

`Exp9982` advances FR-11 continuous self-learning in Victris from `v42_exp9968` to `v43_exp9982` with Universal-Portfolio Parameter-Free OCP (`UP-OCP`), Online Localized Conformal Prediction (`OLCP`), Conformal Policy Control (`CPC`), Streaming Prefix-Drift Hallucination Guard (`SHARS`), and 43-generation Conformal Elo under the external 1000 ms reply gate only.

## Phase 2 — Deterministic 3-Shard `L_pad=1024` `lettucedetect-acl` GPU1 Logits & Token Traces and 840-Item Admission (`Exp9983`–`Exp9986`)

`Exp9983`, `Exp9984`, and `Exp9985` collect deterministic dual-pass `L_pad=1024` frozen `Qwen3.8-27B` logits for all three `Exp9980` `lettucedetect-acl` shards (`0:280`, `280:560`, `560:840`; 560 live GPU1 forwards and 28 raw `.npy` pairs per shard, `spot_check_max_abs_logit_error=0.0`, `label_access_count=0`, unified `verifier_check`, task-linked `gpu_telemetry`, per-answer-token UTF-8 byte-offset traces including Yamada & Arase predictability and `GURI` logit-margin stability with zero extra GPU passes).

`Exp9986` admits all `840` `lettucedetect-acl` items across `Exp9983`–`Exp9985`, cold-recomputes all `84` raw `.npy` pairs in float64 (`diff <= 1e-12`), verifies UTF-8 byte-offset token traces, derives symmetric `CGM` + Semantic-Energy + Spilled-Energy + CORTEX + free-energy-dispersion + `GURI` margin + `SHARS` cumulative prefix-drift features with `label_access_count=0`, and publishes hashed `TRAIN300/CAL240/TEST300`, `STREAM300`, and trace views.

## Phase 3 — `lettucedetect-acl` Prospective Static & 11-Source Transfer + Token/Span Localization, Cross-Regime Shifted Self-Learning, and Sealed `TEST300` + 12-Benchmark `Mycelium` `k=3` Audit (`Exp9987`–`Exp9989`)

`Exp9987` fulfills the `Energy-Based Calibrated-Decision Training Floor` on `TRAIN300/CAL240`, sealing 22 prospective item arms (10 in-domain + 12 unchanged zero-shot heads from all 11 retained authorities) plus frozen token/span localization heads and `Pure-CAL240` `FST-CP`/`CiteGuard` Span-FDR/`HG-CRC`/`DS-CP`/`CSA`/`CLIFT`/`e-Closure` strictly before `TEST300` access.

`Exp9988` runs TAUTOLOGY-clean causal delayed-block FR-11 shifted self-learning (`V835 HaluEval/summarization` long-form prior vs `V836 lettucedetect-readme` same-family shorter prior -> `lettucedetect-acl` `STREAM300`, 10 blocks of 30) with local helper isolation, `KAN-CL`, non-interfering `UP-OCP`/`OLCP`/Counterfactual IPW-OCP/Corrupted-Feedback OCP shadows, real E2E-020 exit-73 recovery (`0.0` diff), and V842 + V840–V825 shadows.

`Exp9989` authenticates `Exp9987` and `Exp9988` seals before opening `Exp9980` `TEST300` labels and character spans once (`N=300`, 10,000 draws, `seed=9980`), auditing long-form `GAP-ORACLE-DISTINCT`, symmetric `CGM`, `TOUCKAN` vs `KAN-TSL`, ground-truth token/span localization + `CiteGuard` Span-FDR + Yamada & Arase / `GURI` / `SHARS` diagnostics, 11-source transfer (`Summ` vs `README`), shifted self-learning, and updating V840 `Exp9963` to a **12-benchmark *Mycelium* meta-synthesis (`N=3,500`, `k=3` `grounded long-form synthesis`)**.

## Phase 4 — Qualified Native `L_pad=1024` Complete-Service Cost, Zero-Unsafe 22-Head + Token/Span Pure-Rust Parity, and Unconditional V842 Capstone (`Exp9990`–`Exp9992`)

`Exp9990` qualifies 3 fresh GPU1 processes at `L_pad=1024` on the first 100 sealed `lettucedetect-acl` `TEST300` items (`600` live forwards, `0.0` drift, `100%` parity, direct-import strict-`mypy` clean, controlled shared-prep A/B `0.0` diff, task-linked `gpu_telemetry`, fine-grained monotonic subphase spans), measures V842 overhead and frozen-LLM Amdahl ceilings, and updates the 2026 external hardware/Rust map with zero local speedup claims.

`Exp9991` implements TAUTOLOGY-clean zero-unsafe `crates/carnot-core/src/bin/contrastive_energy_9991.rs` (FR-05/FR-08/NFR-01/NFR-02) scoring all `840` admitted `lettucedetect-acl` items across all 22 item heads, token/span heads, and all `Pure-CAL240` lanes (`<=1e-12` float64 parity, `100%` decision agreement, `0` unsafe).

`Exp9992` unconditionally reconciles all 14 V842 outcomes (`Exp9979`–`Exp9992`), recomputes stable G1–G4 via `scripts/publication_gate.py --json`, preserves V789–V841 lineage read-only (`historical_lineage_count=53`), emits fine-grained subphase profiling (`launch`, `input_load`, `compute`, `owned_gates`, `cold_replay`, `artifact_gates`, `health_run`, `publication`) per V841 operational retro, integrates `Exp9981` `L_pad=1024` qualification and `Exp9989`'s 12-benchmark *Mycelium* `k=3` synthesis update, asserts `milestone == "2026.12.842"` and exact `task_id` identity on every row, enforces `<10 MB` primary JSON via hashed sidecars, and freezes honest continuation boundaries for V843.

## Complete cost and hardware requirements

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | 24-thread / 125 GiB host: current-milestone gating checks first under `current_milestone_only_v1` with `historical_contract_inputs.py` read-only, direct-import strict `mypy`, and AST import inspection, then bounded non-blocking `health_run`; 84-pair float64 recompute, 22-arm + token/span fitting, 10,000-draw paired bootstrap, 12-benchmark DerSimonian-Laird meta-update, real E2E-020 exit-73 recovery, and owned Rust `cargo build --release`/`test`/`clippy`. |
| Private disk | At least 20 GiB free for 84 fresh `L_pad=1024` `lettucedetect-acl` raw dual-pass `.npy` logit pairs, per-answer-token UTF-8 trace sidecars, hashed artifacts, per-item checkpoints, Rust build artifacts, and logs. |
| Dual RTX 3090 24 GB (GPU1) | Verify CUDA offload under exclusive `GpuLease`. Five tasks (`Exp9981` `L_pad=1024` qualification, `Exp9983`–`Exp9985` Shards A/B/C, and `Exp9990` native complete-service cost) use GPU1 (`CUDA_VISIBLE_DEVICES=1`) at `L_pad=1024` (`generated_tokens=0`), logging explicit task-linked `gpu_telemetry`, `gpu_monitor_available`, `concurrent_model_count=1`, `runner_selection="single_gpu_leased_gpu1"`, and fine-grained runner-entry monotonic phase spans. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`, `architecture=qwen35`, `sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`); pin GGUF, embedded tokenizer, and `libggml-*.so` hashes; `generated_tokens=0` across all five GPU tasks (`Exp9981`, `Exp9983`–`Exp9985`, `Exp9990`). |
| Victris `arena-sim` wheel | Optional local wheel; absent wheel qualifies `Exp9982` cleanly offline (`verdict_class=null`, `heldout_matches_played=0`). |
| KV260 / PolarFire / GateMate / Wishlist | Preserve existing KV260 `k_max<=5`, PolarFire Linux CPU, and unchanged GateMate JTAG blocker. `KLIMA` (`2501.07733`), GNN-SAT (`2504.01173`, `2602.08745`), `2610.13368` Onsager FPGA Ising, `2610.40522` PUBO Versal FPGA Ising, `Duchstf/KANELE` FPGA'26 Best Paper, `2512.18921`, `KA-CIM`, `srigas/jaxKAN`, `stergiosba/kanx`, `VlaDexa/burn-efficient-kan`, `AndresCdo/kan-rust`, Extropic `Z1`/`THRML`/`Torx`/`Thermalizers`, Logical Intelligence `Kona 1.0`/`Aleph`, NPU, and larger FPGAs stay external leads with zero local speedup claims. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at each phase boundary, before and after minute-scale calls, and inside long loops (`<=60s` heartbeat) so every silence gap stays below 600 seconds. Files over 200 lines must be written in chunks of at most 200 lines with progress messages between calls. Each task stops measurement by 3300 seconds, reserving 1200 seconds for verification and 300 seconds for publication within the 4800-second hard cap. Every task obeys `gate_policy = current_milestone_only_v1`, keeps `historical_contract_inputs.py` unmodified, imports helpers directly from defining modules for strict `mypy`, uses AST import inspection, explicitly asserts `milestone=="2026.12.842"`, exact `task_id`, exact `experiment_id`, and all four severity branches of unified `verifier_check` in owned tests, initializes fine-grained execution phase clocks strictly at runner entry, emits explicit `target_model` provenance, append-only monotonic `phase_timings_s`, `task_timestamps`, `task_clock_reference`, and `runner_identity`, and records required field `health_run`.

`Exp9979` (contract) and `Exp9981` (`L_pad=1024` GPU1 runtime qualification) use Claude Opus (`max_turns=100`). Formulaic ACL Shards A/B/C, 840-item admission, and zero-unsafe 22-head + token/span pure-Rust parity (`Exp9983`, `Exp9984`, `Exp9985`, `Exp9986`, `Exp9991`) use Codex `gpt-6.1-sol`. Cohort authority, Victris v43, prospective static/11-source transfer + token localization, shifted self-learning, sealed `TEST300` + 12-benchmark `Mycelium` audit, native `L_pad=1024` service cost, and capstone reconciliation (`Exp9980`, `Exp9982`, `Exp9987`, `Exp9988`, `Exp9989`, `Exp9990`, `Exp9992`, each `max_turns=50`) use Claude Sonnet. All five GPU tasks declare `unsloth/Qwen3.8-27B-GGUF` with `model_load_no_generation` (`generated_tokens=0`); all nine CPU tasks declare `no_model_load` and `MODEL_SPECS: []` with explicit `target_model`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9979`, `Exp9982`, and `Exp9992` have no structured upstream gate.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9979-contract | None; authenticate own inputs |
| exp9980-acl-cohort-authority | exp9979-contract.contract_ready_score |
| exp9981-pad1024-runtime-determinism | exp9979-contract.v826_runtime_retained_score; exp9980-acl-cohort-authority.acl_cohort_authority_ready_score |
| exp9982-victris-upocp-olcp-cpc-shars | None; authenticate own inputs |
| exp9983-acl-logits-a | exp9981-pad1024-runtime-determinism.pad1024_runtime_ready_score; exp9980-acl-cohort-authority.acl_cohort_authority_ready_score |
| exp9984-acl-logits-b | exp9981-pad1024-runtime-determinism.pad1024_runtime_ready_score; exp9980-acl-cohort-authority.acl_cohort_authority_ready_score |
| exp9985-acl-logits-c | exp9981-pad1024-runtime-determinism.pad1024_runtime_ready_score; exp9980-acl-cohort-authority.acl_cohort_authority_ready_score |
| exp9986-acl-admission | exp9980-acl-cohort-authority.acl_cohort_authority_ready_score; exp9983-acl-logits-a.acl_logits_a_ready_score; exp9984-acl-logits-b.acl_logits_b_ready_score; exp9985-acl-logits-c.acl_logits_c_ready_score |
| exp9987-acl-prospective-energy | exp9986-acl-admission.acl_admission_ready_score; exp9979-contract.static_methods_ready_score; exp9979-contract.v840_mmlupro_heads_retained_score; exp9979-contract.v838_nlifever_heads_retained_score; exp9979-contract.v837_tool_heads_retained_score; exp9979-contract.v836_readme_heads_retained_score; exp9979-contract.v835_summ_heads_retained_score; exp9979-contract.v834_gsmplus_heads_retained_score; exp9979-contract.v833_prmbench_heads_retained_score; exp9979-contract.v831_fever_heads_retained_score; exp9979-contract.v830_qa_heads_retained_score; exp9979-contract.v829_dialogue_heads_retained_score; exp9979-contract.v828_general_heads_retained_score |
| exp9988-acl-shifted-self-learning | exp9986-acl-admission.acl_admission_ready_score; exp9979-contract.online_methods_ready_score; exp9979-contract.v835_summ_heads_retained_score; exp9979-contract.v836_readme_heads_retained_score |
| exp9989-acl-decision-audit | exp9986-acl-admission.acl_admission_ready_score; exp9987-acl-prospective-energy.acl_static_predictions_ready_score; exp9988-acl-shifted-self-learning.acl_online_predictions_ready_score |
| exp9990-acl-complete-cost | exp9981-pad1024-runtime-determinism.pad1024_runtime_ready_score; exp9987-acl-prospective-energy.acl_static_predictions_ready_score; exp9988-acl-shifted-self-learning.acl_online_predictions_ready_score |
| exp9991-acl-rust-parity | exp9986-acl-admission.acl_admission_ready_score; exp9987-acl-prospective-energy.acl_static_predictions_ready_score |
| exp9992-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9979 through Exp9992, in this exact order. Each path is a distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9979-contract | results/experiment_9979_v842_contract.json |
| 2 | 1 | exp9980-acl-cohort-authority | results/experiment_9980_v842_acl_cohort_authority.json |
| 3 | 1 | exp9981-pad1024-runtime-determinism | results/experiment_9981_v842_pad1024_runtime_determinism.json |
| 4 | 1 | exp9982-victris-upocp-olcp-cpc-shars | results/experiment_9982_v842_victris_upocp_olcp_cpc_shars.json |
| 5 | 2 | exp9983-acl-logits-a | results/experiment_9983_v842_acl_logits_a.json |
| 6 | 2 | exp9984-acl-logits-b | results/experiment_9984_v842_acl_logits_b.json |
| 7 | 2 | exp9985-acl-logits-c | results/experiment_9985_v842_acl_logits_c.json |
| 8 | 2 | exp9986-acl-admission | results/experiment_9986_v842_acl_admission.json |
| 9 | 3 | exp9987-acl-prospective-energy | results/experiment_9987_v842_acl_prospective_energy.json |
| 10 | 3 | exp9988-acl-shifted-self-learning | results/experiment_9988_v842_acl_shifted_self_learning.json |
| 11 | 3 | exp9989-acl-decision-audit | results/experiment_9989_v842_acl_decision_audit.json |
| 12 | 4 | exp9990-acl-complete-cost | results/experiment_9990_v842_acl_complete_cost.json |
| 13 | 4 | exp9991-acl-rust-parity | results/experiment_9991_v842_acl_rust_parity.json |
| 14 | 4 | exp9992-capstone | results/experiment_9992_v842_capstone.json |

## Embedded execution YAML contract

```yaml
milestone: 2026.12.842
milestone_title: V841 Retained Lineage & 11-Source Transfer Heads, Range-Checked All-Eligible-Official-Holdout lettucedetect-acl
  Long-Form Synthesis Authority (Fixing Exp9966 Brittle len==78 Check to Admit All 79 Measured Official Test Rows Across 840
  Items, 78.85% >512 Tokens, Ground-Truth Spans), First L_pad=1024 Deterministic GPU1 Runtime Qualification (gpu1_fa_fp32_nographs_nb1024),
  3-Shard L_pad=1024 Logits (CGM, Semantic/Spilled Energy, Yamada-Arase Predictability, GURI Margin, SHARS Prefix Drift) &
  840-Item Admission, Sealed TEST300 Long-Form GAP-ORACLE-DISTINCT + Token/Span Localization + 12-Benchmark Mycelium k=3 Regime
  Synthesis Update (N=3,500), Cross-Regime Shifted Self-Learning (Summ vs README -> ACL, KAN-CL + UP-OCP/OLCP/IPW-OCP Shadows),
  Qualified Native L_pad=1024 Service Cost & Zero-Unsafe 22-Head Pure-Rust Parity, Fine-Grained Subphase Profiling, and Victris
  v43 (UP-OCP/OLCP/CPC/SHARS)
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9979-contract
  title: 'Exp9979: Qualify 14-task V842 contract with read-only historical_contract_inputs.py (V780-V841 isolation), fine-grained
    runner-entry subphase spans, unified verifier_check predicate, strict-mypy direct-import hygiene, and retain 12 passed
    upstream assets (Exp9774 L_pad=512 runtime + all 11 passed transfer head authorities Exp9958-Exp9799) plus V841 lineage'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9979_v842_contract.json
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
  prompt: "CONTEXT:\nV841 (2026.12.841) ran 4 executed tasks cleanly in 25.8 min with zero adversarial warnings or criticals\
    \ (results/operational_retro_2026_12_841.json, sha256:154715af08daf29d0e08e6484918c26e8147c3f08cdacdbdc2987c51bb24e52f):\
    \ Exp9965 contract passed (contract_ready_score=1), Exp9968 Victris v42_exp9968 passed offline null (victris_v42_ready_score=1,\
    \ max_tick_ms=0.6745), and Exp9978 capstone reconciled all 14 outcomes cleanly (reconciliation_ready_score=1, G1-G4 all\
    \ true, identity_issues=[]). Forensic audit isolated ONE brittle exact-equality check in Exp9966 (acl_cohort_authority_9966.py:295\
    \ checked len(official) != 78 when the exact frozen tokenizer + corpus-bounded 12-word shingle filter measured 79 eligible\
    \ official test rows and 903 total eligible unique-context rows — 1 MORE clean official test row!). Exp9966 materialized\
    \ NO public_roster.json and NO evaluator vault (zero exposure), and Exp9967 and Exp9969-Exp9977 pre-gate blocked cleanly\
    \ with zero wasted GPU time. Keep blocked Exp9966 and disqualified V840 Exp9961 strictly diagnostic-only.\nPreserved V841\
    \ assets on disk:\n- Preserved V841 design: openspec/change-proposals/research-roadmap-v841-preserved-20261208.md (sha256:546dd6ff13604ddd76eb269f05a2640fd81e29fbe57788ccff5dde914e57e6c0)\n\
    - Preserved V841 queue: openspec/change-proposals/research-roadmap-v841-queue-preserved-20261208.yaml (sha256:25ed2e2a23826826ccee6cd2dd22f209f59105b35ebf2ab121dd6549a7eb8ea2)\n\
    - V841 contract inputs: openspec/change-proposals/v841-contract-inputs.json (sha256:83bd9fd27cc8c4024c3a9e460341471b1f80d68cca9e2da4f21795698ff7c9ec)\n\
    - V841 capstone: results/experiment_9978_v841_capstone.json (sha256:b5b52871af5f57c4a90e440498856a79490c5e3d30760373402a1b7b996d38d9)\n\
    - V841 contract: results/experiment_9965_v841_contract.json (sha256:d2a1460b14bc14eb25edb51e53b0247b5071bb1d5c76904334ba17c02db3918d)\n\
    - V841 Victris v42: results/experiment_9968_v841_victris_counterfactual_cgm_ebr.json (sha256:1ad550a409e1e97e4330f8f95671bdb44f48e674c9c79a356293ccdaee3951e4)\n\
    - V840 11-benchmark synthesis: results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json (sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc)\n\
    - V840 capstone: results/experiment_9964_v840_capstone.json (sha256:55a476f942e695d9ff2fd2b188b324e3df96f36072eca4bfb163eb35c9c33f09)\n\
    Twelve passed upstream scientific assets to retain directly (plus V841 passed lineage Exp9965/Exp9968/Exp9978 and V840\
    \ Exp9963/Exp9964):\n- Exp9774 L_pad=512 GPU1 runtime: results/experiment_9774_v826_pad512_runtime_determinism.json (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7)\n\
    - Exp9958 V840 MMLU-Pro heads: results/experiment_9958_v840_mmlupro_prospective_energy.json (sha256:5564f133af1104643b812570fc8d794255f317605d3e2d597dfe1dc0fb0a2c8c)\n\
    - Exp9933 V838 NLI-FEVER heads: results/experiment_9933_v838_nlifever_prospective_energy.json (sha256:336196c8f8a574c567e585dd8bea1f0bc56b9edf3cbd9ca13f05862e1007f62c)\n\
    - Exp9920 V837 Tool-Output heads: results/experiment_9920_v837_tool_prospective_energy.json (sha256:76a0c1af8605edb7c839d3e8c1c072b2d41873e206a3434928c1bb26da3ec7d9)\n\
    - Exp9907 V836 README heads: results/experiment_9907_v836_readme_prospective_energy.json (sha256:6c22ae7a85657b94843afb5c8e52b1e819340248b918dbfab84750e4317d12a6)\n\
    - Exp9894 V835 Summ heads: results/experiment_9894_v835_summ_prospective_energy.json (sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12)\n\
    - Exp9881 V834 GSM-Plus heads: results/experiment_9881_v834_gsmplus_prospective_energy.json (sha256:6d33b9de43366db801d585558a7cdd25b214f1ec7be43cc3e0ca84452d3e0e1c)\n\
    - Exp9868 V833 PRMBench heads: results/experiment_9868_v833_prmbench_prospective_energy.json (sha256:b2e4586b63b935718be789a441ed7093ce8c7200daf905af3a9eb1ff96063d75)\n\
    - Exp9838 V831 FEVER heads: results/experiment_9838_v831_fever_prospective_energy.json (sha256:65a9104290c62c9c3d0983afcd3ccdd9ee96889ed52325ed41db66339ee2e830)\n\
    - Exp9825 V830 QA heads: results/experiment_9825_v830_qa_prospective_energy.json (sha256:a0dbc712823fc547937a4f5e7b7722ae13c1520000a0bd2e27232dc0aecdcd2a)\n\
    - Exp9812 V829 Dialogue heads: results/experiment_9812_v829_dialogue_prospective_energy.json (sha256:78203e423bc103897e36db4a5fb3753d72a1c714702042a1357c57b1da33c711)\n\
    - Exp9799 V828 General heads: results/experiment_9799_v828_prospective_contrastive_energy.json (sha256:0070d4773bd0c21d769c082194e700b7fae1e43ad5389dc48829fd9f8f1f113d)\n\
    \nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v841_contract.py (READ-ONLY passed V841 reference)\n- python/carnot/reporting/v841_contract_evidence.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9965_v841_contract.py (READ-ONLY)\n- tests/python/test_v841_contract_9965.py\
    \ (READ-ONLY)\n- openspec/change-proposals/v841-contract-inputs.json (READ-ONLY)\n\nTASK:\nQualify the 14-task V842 (2026.12.842)\
    \ contract in new V842-owned files only, isolating V780-V841 data-driven in openspec/change-proposals/v842-contract-inputs.json\
    \ without modifying historical_contract_inputs.py.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-contract-9979/spec.md\n\
    \   - openspec/change-proposals/v842-contract-inputs.json\n   - python/carnot/reporting/v842_contract.py\n   - python/carnot/reporting/v842_contract_evidence.py\n\
    \   - scripts/experiments/experiment_9979_v842_contract.py\n   - tests/python/test_v842_contract_9979.py\n2. Authenticate\
    \ exact byte-for-byte parity between openspec/change-proposals/research-roadmap-vNEXT.md embedded YAML and research-roadmap.yaml\
    \ (or preserved V842 copies on rollover), verify all 14 task IDs (exp9979-contract through exp9992-capstone) and structured\
    \ gated_on contracts, retain all 12 passed upstream scientific assets plus V841 passed lineage (Exp9965/Exp9968/Exp9978)\
    \ and V840 Exp9963/Exp9964 by SHA256, and keep blocked Exp9966 and disqualified Exp9961 strictly diagnostic-only.\n3.\
    \ VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks\
    \ of code created or changed in milestone 2026.12.842 plus every existing test importing a changed module via AST import\
    \ inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any older milestone file.\n- Run repository\
    \ health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and record required field health_run (what\
    \ ran, every failure, every timeout). A health_run result never alters a gate, verdict, or score.\n- Wall-clock timings\
    \ are reported measurements only (never pass/fail assertions, except the external Victris 1000 ms reply budget).\n- Unified\
    \ verifier_check predicate (required on every task, unit-tested across all 4 severity branches: clean -1, info-only 0,\
    \ warning 1, critical 2): pass iff not timed_out and loaded and max_severity <= 0 and warning_count == 0 and critical_count\
    \ == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n- Strict mypy direct-import rule (preventing V840\
    \ Exp9961 implicit re-exports): import every helper directly from its defining module. Run mypy --config-file=/dev/null\
    \ --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone ==\
    \ '2026.12.842', exact task_id, and exact experiment_id in owned unit tests.\n- Per V841 operational retro (results/operational_retro_2026_12_841.json),\
    \ emit fine-grained runner-entry append-only monotonic phase_timings_s separating launch, input_load, compute/measurement,\
    \ owned_gates, cold_replay, artifact_gates, health_run, and publication, plus explicit task_timestamps (started_at_utc,\
    \ ended_at_utc, wall_time_s) and task_clock_reference.\n- Emit target_model provenance explicitly on every artifact, gate_policy\
    \ = 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, and phase_timing_basis.\n\nCONCRETE STEPS:\n1. Initialize fine-grained monotonic runner-entry phase\
    \ clocks (launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run, publication) and emit a flushed\
    \ startup progress line.\n2. Read the V841 contract reference files and write openspec/capabilities/v842-contract-9979/spec.md\
    \ and openspec/change-proposals/v842-contract-inputs.json.\n3. Implement python/carnot/reporting/v842_contract.py, v842_contract_evidence.py,\
    \ and scripts/experiments/experiment_9979_v842_contract.py in <=200-line chunks using direct imports and unified verifier_check.\
    \ Print flushed progress lines after each chunk.\n4. Write tests/python/test_v842_contract_9979.py reaching 100.0 percent\
    \ owned statement coverage (asserting milestone=='2026.12.842', exact task_id, exact experiment_id, all 4 verifier_check\
    \ branches, rollover-safe preserved roadmap authentication, and tamper rejection).\n5. Run owned pytest + coverage, ruff,\
    \ format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s).\
    \ Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (9979), task_id ('exp9979-contract'), milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class,\
    \ honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle\
    \ (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, contract_ready_score,\
    \ source_ready_score, static_methods_ready_score, online_methods_ready_score, replay_authority_ready_score, v826_runtime_retained_score,\
    \ v840_mmlupro_heads_retained_score, v838_nlifever_heads_retained_score, v837_tool_heads_retained_score, v836_readme_heads_retained_score,\
    \ v835_summ_heads_retained_score, v834_gsmplus_heads_retained_score, v833_prmbench_heads_retained_score, v831_fever_heads_retained_score,\
    \ v830_qa_heads_retained_score, v829_dialogue_heads_retained_score, v828_general_heads_retained_score, v840_lineage_retained_score,\
    \ v841_lineage_retained_score, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9979_v842_contract.py --date {date}. Do NOT\
    \ push. Do NOT modify scripts/research_conductor.py."
- id: exp9980-acl-cohort-authority
  title: 'Exp9980: Seal 840 completely unexposed unique-context span-labeled scientific-paper long-form synthesis items from
    cached lettucedetect-acl (arXiv:2607.00895, <=1024 Qwen3.8-27B tokens, Range-Checked All-Eligible-Official-Holdout Rule
    fixing Exp9966 brittle len==78 check to admit all 79 measured eligible official test rows + 221 disjoint train rows in
    balanced TEST300, TRAIN300/CAL240/TEST300, sealed TEST300 vault)'
  phase: 1
  track: evaluation
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9980_v842_acl_cohort_authority.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9979-contract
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
  prompt: "CONTEXT:\nV840 Exp9963 (results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json, sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc)\
    \ synthesized all 11 sealed L_pad=512 benchmarks (N=3,200) and proved that grounded long-form synthesis is the ONLY Mycelium\
    \ regime with positive energy lift (+0.0697 AUROC, +0.0299 Brier), yet had only k=2 benchmarks (dialogue, summ) because\
    \ L_pad=512 excluded longer synthesis corpora.\nIn V841, Exp9966 (results/experiment_9966_v841_acl_cohort_authority.json,\
    \ sha256:cfa800620672298f4abae8b258a10d004c9e3d9804d6add84412784f9b6485e8) verified cached lettucedetect-acl (arXiv:2607.00895,\
    \ CC-BY-4.0, verifier_is_oracle=false) with frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,\
    \ vocab_only=True) and measured 903 strictly unexposed unique-context items <=1024 tokens (448 faith, 455 hallu; 79 official\
    \ test-00000 + 824 train-00000; 78.85 percent strictly in 513..1024 tokens; answer_len_auroc=0.5366; ctx_len_auroc=0.5074;\
    \ median hallu span fraction 0.1433; excluded_shingle_overlap_count=1 vs V823-V840). Exp9966 passed all 10 technical gates\
    \ and blocked solely on brittle exact-equality len(official) != 78, materializing zero public roster and zero evaluator\
    \ vault (zero exposure).\nPinned source files on disk:\n- test-00000-of-00001.parquet (sha256:b0c28111ce1dfe21a3d8082438b561c7001cd8e5406cf5c1c3b48aa156524572)\n\
    - train-00000-of-00003.parquet (sha256:a96134e12a283527daf507aa8635d30e0d53bb4b4fc1435e1513435c989fd534)\n\nEXISTING CODE\
    \ TO READ FIRST:\n- python/carnot/reporting/acl_cohort_authority_9966.py (READ-ONLY V841 diagnostic reference — fix ONLY\
    \ the brittle len(official) != 78 equality via the Range-Checked All-Eligible-Official-Holdout Rule; keep the exact eligibility\
    \ filter unchanged!)\n- python/carnot/reporting/readme_cohort_authority_9901.py (READ-ONLY passed V836 span-labeled cohort\
    \ reference)\n- python/carnot/reporting/mmlupro_cohort_authority_9940.py (READ-ONLY passed V839 reference)\n\nTASK:\n\
    Seal an 840-item unique-context, 50/50 balanced, span-labeled lettucedetect-acl cohort authority (TRAIN300 / CAL240 /\
    \ TEST300, 420 hallu / 420 faith) strictly before TEST300 label/span vault materialization, with zero label-driven reselection.\n\
    1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-cohort-authority-9980/spec.md\n   - python/carnot/reporting/acl_cohort_authority_9980.py\n\
    \   - scripts/experiments/experiment_9980_v842_acl_cohort_authority.py\n   - tests/python/test_v842_acl_cohort_authority_9980.py\n\
    2. Keep the exact same deterministic eligibility filter as Exp9966: filter lettucedetect-acl rows (dataset == 'lettucedetect-acl'),\
    \ verify Unicode span bounds (0 <= start < end <= len(answer)), verify exact dual-pass token counts <=1024 using frozen\
    \ Qwen3.8-27B GGUF vocab_only=True (conditional 'Context:\\n<context>\\n\\nQuestion:\\n<question>\\n\\nAnswer:\\n<answer>'\
    \ and unconditional 'Question:\\n<question>\\n\\nAnswer:\\n<answer>'), enforce unique contexts, and reject any candidate\
    \ sharing a 12-word shingle with any prior evaluated cohort roster (V823-V840, bounded corpus-only scan so tests finish\
    \ in <60s). Note Exp9966 materialized no public_roster.json so it adds zero overlap.\n3. Enforce the Range-Checked All-Eligible-Official-Holdout\
    \ Rule (fixing Exp9966's brittle len(official) != 78 check): require 75 <= len(official) <= 150 (expecting exact measured\
    \ 79 on the pinned parquets) and verify algebraic class-pool feasibility (official_c <= 150 and train_c >= (150 - official_c)\
    \ + 270 for both classes 0 and 1). Deterministically seal 840 items using fresh seed=9980 (sha256('9980:rank:' + context_sha256)):\
    \ place ALL eligible official test-00000 items (79) strictly inside TEST300 supplemented by 300 - len(official) (221)\
    \ strictly unique-context disjoint train-00000 items to reach balanced 150 hallu / 150 faith TEST300, and draw balanced\
    \ TRAIN300 (150/150) and CAL240 (120/120) exclusively from remaining disjoint train-00000 unique contexts. Record public_roster.json\
    \ (zero TEST300 labels or spans) separately from private evaluator_vault.json (TEST300 binary labels + character spans)\
    \ with roles_sealed_before_label_access=true, and report answer_len_auroc, ctx_len_auroc, gt512_fraction, official_test_count\
    \ (79), and median_hallu_span_fraction.\n4. Emit explicit target_model provenance bound to Qwen3.8-27B tokenizer-only\
    \ metadata (inference_invoked=false, weights_loaded_for_inference=false).\n5. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n\
    - Compute every *_ready_score strictly from checks of code created or changed in milestone 2026.12.842 plus every existing\
    \ test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (preventing V840 Exp9961 implicit re-exports): import every helper directly from its\
    \ defining module. Run mypy --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly\
    \ with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and exact experiment_id in owned unit\
    \ tests.\n- Per V841 operational retro (results/operational_retro_2026_12_841.json), emit fine-grained runner-entry append-only\
    \ monotonic phase_timings_s separating launch, input_load, compute/measurement, owned_gates, cold_replay, artifact_gates,\
    \ health_run, and publication, plus explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s) and task_clock_reference.\n\
    - Emit target_model provenance explicitly on every artifact, gate_policy = 'current_milestone_only_v1', verdict_class\
    \ (closed enum: positive | circular_positive | null | blocked | disqualified | partial — never use partial for external\
    \ upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\
    \nCONCRETE STEPS:\n1. Initialize fine-grained monotonic runner-entry phase clocks and emit a flushed startup progress\
    \ line.\n2. Read the reference cohort authorities and write openspec/capabilities/v842-acl-cohort-authority-9980/spec.md.\n\
    3. Implement python/carnot/reporting/acl_cohort_authority_9980.py and scripts/experiments/experiment_9980_v842_acl_cohort_authority.py\
    \ in <=200-line chunks using direct imports and unified verifier_check. Print flushed progress lines after each chunk\
    \ and during tokenization/exposure scans.\n4. Write tests/python/test_v842_acl_cohort_authority_9980.py reaching 100.0\
    \ percent owned statement coverage (asserting milestone=='2026.12.842', exact task_id, exact experiment_id, all 4 verifier_check\
    \ branches, boundary official holdout counts 78/79/80 passing and <75 or infeasible class balance failing closed, zero\
    \ TEST300 label leakage in public_roster.json, and zero overlap).\n5. Run owned pytest + coverage, ruff, format, strict\
    \ mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress\
    \ lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary,\
    \ before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify),\
    \ and inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9980), task_id ('exp9980-acl-cohort-authority'),\
    \ milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, acl_cohort_authority_ready_score, cohort_size (840), unique_context_count\
    \ (840), split_counts, class_counts, split_class_counts, eligible_candidate_count, official_test_count (79), min_official_test_count\
    \ (75), max_official_test_count (150), max_total_tokens, gt512_fraction, answer_len_auroc, ctx_len_auroc, median_hallu_span_fraction,\
    \ prior_exposure_overlap_count (0), roles_sealed_before_label_access (true), evaluator_vault_unopened (true), public_roster_reference,\
    \ evaluator_vault_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9980_v842_acl_cohort_authority.py --date {date}.\
    \ Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9981-pad1024-runtime-determinism
  title: 'Exp9981: Qualify Carnot''s first L_pad=1024 deterministic dual-pass frozen Qwen3.8-27B GPU1 runtime (gpu1_fa_fp32_nographs_nb1024
    with fallback rung; 0/200 canary glitches, 0.0 pad/3-process/dual-pass isolation parity, scale-aware CPU reference r>=0.99,
    zero OOMs, explicit GPU VRAM telemetry & fine-grained subphase spans)'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 100
  estimated_wall_time_min: 22
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9981_v842_pad1024_runtime_determinism.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9979-contract
    artifact_field: v826_runtime_retained_score
    op: ==
    value: 1
  - upstream: exp9980-acl-cohort-authority
    artifact_field: acl_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9967-pad1024-runtime-determinism
    verdict: blocked_gate_check_failed
    addressed_by: In V841, Exp9967 (sha256:a5e8e08e678428f5634ee9815a5e3028eab5c2b9aef1038cbbb69e4879f09b01) was cleanly pre-gate
      blocked before GPU execution because upstream Exp9966 returned acl_cohort_authority_ready_score=0 solely on its brittle
      len(official) != 78 check (actual measured eligible official test rows = 79). Exp9980 fixes Exp9966 via the Range-Checked
      All-Eligible-Official-Holdout Rule, unblocking Exp9981 cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9761-pad512-runtime-determinism
    verdict: complete_null_v825_pad512_runtime
    addressed_by: 'In V825, Exp9761 (sha256:242abe7d051e6235445c7a101a7d08d4d3b9d6482b29e0fb638a4176b4a025d9, 1314.7s, zero
      flags) passed ALL bit-exact GPU checks at L_pad=512 (0/200 canary glitches, 12/12 pad invariance 0.0, 36/36 3-process
      parity 0.0, 48/48 dual-pass isolation 0.0, oom_count=0, isolated CPU backend_counts=[1], pooled N=892 CPU correlations
      nll=0.99957, entropy=0.99927, marginal_energy=0.99846, spill=0.99816). It failed pad512_runtime_ready_score=0 solely
      on two scale-unadjusted single-row CPU checks: 7-token unit=0 conditional (marginal_energy r=0.93589 vs 0.95 while top1=1.0,
      dNLL=0.00757) and higher-NLL unit=2 unconditional (dNLL=0.05484 vs 0.05 while mean_nll=1.820 -> relative_dNLL=0.0301
      and all 4 r>=0.9987), while never testing GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1 with flash_attn=True at L_pad=512. Exp9774
      runs a 2-rung GPU1 ablation (Rung 1 gpu1_fa_fp32_nographs_nb512 with GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1; Rung 2 gpu1_fa_default_nographs_nb512
      fallback), keeps all 0.000000 GPU determinism checks unchanged, adds scale-aware per-row CPU parity (relative_dNLL<=0.05,
      dNLL<=0.06, short T<20 me/sp r>=0.90 alongside T>=20 r>=0.95 and strict pooled r>=0.995..0.999), and enforces direct
      MAE bounds on the actual Exp9763 localized_contrastive_energy and probability_length_rich features plus a 2610.28937
      FP32-vs-default shift audit.'
    retire_if_same_verdict: true
  - experiment_id: exp9736-runtime-determinism
    verdict: complete_null_v823_runtime_determinism
    addressed_by: In V823, Exp9736 (sha256:b02f98fa77201db562d3993d7286561a6265c252045b19b56ef9ac5979102c18) proved GPU0 and
      GPU1 share an identical ~3.5-5.5 percent sporadic odd-position glitch rate across all 5 flash_attn=False rungs (962/1000
      clean, identical majority SHA256 on both GPUs, 45/45 onsets at odd token indices 85..137, repeats 67/122 bit-identical
      glitch sha256:548de661...), isolating an upstream llama.cpp 0.3.33 qwen35 CUDA kernel race. Exp9748 tests 3 previously
      untested flash_attn=True 200-repeat rungs on GPU1 using majority-hash reference (fixing repeat-0 glitch bias) and qualifies
      built-in bit-exact consensus_3of7 fallback (3 identical SHA256 forwards, max 7 attempts, P(wrong)<1e-5, 0/100 at L_pad=256
      and 0/30 at L_pad=1024) if all single-pass rungs still glitch.
    retire_if_same_verdict: true
  - experiment_id: exp9733-complete-cost
    verdict: complete_blocked_complete_cost
    addressed_by: In V822, Exp9733 (sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d) exposed a 1.62
      percent (32/1980) single-process sporadic glitch rate on Exp9724's cuda_gpu0_fp32_nographs_nb256 config (undetected
      by a 20-repeat canary where (1-0.0162)^20=72.2%). Exp9736 runs a 5-rung 200-repeat stress canary across GPU0, GPU0+CUDA_LAUNCH_BLOCKING+NO_PINNED,
      GPU1 default_nographs, GPU1 fp32_nographs_nb256, and GPU1+blocking+no-pinned, qualifies both L_pad=256 and L_pad=1024
      on the 0/200 rung, and forbids blocked_* verdicts after live GPU runs.
    retire_if_same_verdict: true
  - experiment_id: exp9712-logit-runtime
    verdict: complete_null_frozen_logit_runtime
    addressed_by: In V821, Exp9712 (results/experiment_9712_v821_logit_runtime.json, sha256:6532f6f4ff196f38c9e101af5f9bf5efb9a2b0566f5869e05e1cc01fd980cfb8,
      610.1s, flagged_adversarial=False) passed 35 of 36 checks, achieving 103/103 bit-exact 0.000000 L_pad=256 GPU0 forwards
      with GGML_CUDA_DISABLE_GRAPHS=1 (20/20 canary repeats, 6/6 pilot, 4/4 boundary, 10/10 pad invariance, 34/34+1/1 prefixes,
      L=1024 VRAM 17312 MB, 3/3 shard budgets) and verified true CPU-only isolation (CUDA_VISIBLE_DEVICES='', backend_counts=[1],
      0 CUDA compute buffers). It failed solely on cpu_reference_rows because L_pad=256 (>128) uses cuBLAS FP16-dequantization
      vs CPU AVX Q4_K x Q8_K (unlike Exp9687 unpadded Unit 0 L=20 and Unit 1 L=77 which ran MMQ), leaving top1=1.0000, mean_abs_delta_nll=0.0174/0.0207,
      nll r=0.999994/0.999344, and entropy r=0.999004/0.999277 while shift-sensitive raw-logit -LSE shifted 1.318 on 7-token
      Unit 0 pos=16 (marginal_energy r=0.957420, spill r=0.974566) and 1.841 on 43-token Unit 1 pos=50 (r=0.989520/0.989953).
      Exp9724 tests 4 compiled L_pad=256 CUDA env configs against isolated CPU on Units 0-1, expands isolated CPU alignment
      to ALL 6 pilot units (N=449 answer tokens, L=20..183, where L_pad=256 vs unpadded Exp9687 already hits pooled marginal_energy
      r=0.9985 and spill r=0.9982), keeps every GPU determinism and per-unit probability-parity gate strictly unchanged, and
      enforces pooled energy r>=0.985 + Exp9126 7-feature MAE bounds.
    retire_if_same_verdict: true
  - experiment_id: exp9700-logit-runtime
    verdict: complete_null_frozen_logit_runtime
    addressed_by: 'In V820, Exp9700 (results/experiment_9700_v820_logit_runtime.json, sha256:a22e19455289542761597168d61419b27ea6c64608bd021c2561143b7c7a403d,
      550.9s, 84 GPU0 forwards, flagged_adversarial=False) passed 32/34 gates including 10/10 bit-exact pad-token invariance,
      5/6 pilot rows, 33/34 padded prefixes, 1024-token VRAM cap (17362 MB, oom_count=0), and 3/3 shard budgets (length_bucket_splits=0).
      Forensic audit proved two exact defects: (1) omitting GGML_CUDA_DISABLE_GRAPHS=1 and GGML_CUDA_DISABLE_FUSION=1 caused
      3/83 (3.6 percent) sporadic mid-sequence onset glitches (forward-46 pos>=113, forward-54 boundary-127 repeat pos>=79,
      forward-76 boundary-129 cross pos>=129) while every other forward of those units matched baseline bit-exact 0.00000;
      and (2) cpu_reference ran n_gpu_layers=0 with CUDA_VISIBLE_DEVICES=0 still set, reserving CUDA0 compute buffer (1247.15
      MiB). Exp9712 fixes both via a 5-rung 20-repeat boundary-127 determinism stress canary (GGML_CUDA_DISABLE_GRAPHS=1,
      +GGML_CUDA_DISABLE_FUSION=1, +n_batch=256, +GGML_CUDA_NO_PINNED=1, +GPU1 isolation fallback) plus a truly isolated CUDA_VISIBLE_DEVICES=''''
      CPU-only reference subprocess.'
    retire_if_same_verdict: true
  - experiment_id: exp9689-logit-runtime
    verdict: complete_null_frozen_logit_runtime
    addressed_by: In V819, Exp9689 (results/experiment_9689_v819_logit_runtime.json, sha256:931cbe4f675bb4ef7dd60fee9be1fd32d8b172086b1ab1bd3b3b5f53015f386e,
      491.8s, 107 live GPU0 forwards, flagged_adversarial=False) passed 28/30 gates including 34/34 bit-exact same-length
      causal rows (0.00000), 6/6 same-prompt and 6/6 cross-prompt isolation (0.00000), 1024-token VRAM envelope (17364 MB
      peak, 7.11 GiB free, oom_count=0), and all 3 shard budgets. It failed solely on unpadded cross-bucket rows (k=64 on
      truthfulqa_s00573__gemma-2-9b with 5 answer tokens yielding 4/5=0.80 top1, plus boundary-127/128/129) because variable
      batch lengths cross ggml_cuda_should_use_mmq GEMM buckets. Exp9689 lengths.json also proved all 900 answers have total_tokens
      in [20, 183] (split 422/259/219 across three GEMM buckets). Exp9700 right-pads every sequence (<=256 tokens) to fixed
      length L_pad=256 using deterministic pad_id=model.token_eos() and slices logits[:len(tokens)], eliminating the 422/259/219
      length-bucket confound and making all prefix cutoffs bit-exact 0.00000 while verifying pad-token invariance, single-pass
      CPU alignment, and the 1024-token VRAM envelope.
    retire_if_same_verdict: true
  - experiment_id: exp9676-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V818, Exp9676 (results/experiment_9676_logit_runtime.json, sha256:9159375f917fc9b5fa8c2e6a638e674596975cb870431c75a6ada4b242788525)
      blocked at conductor_pre_gate because Exp9674 returned diagnosis_ready_score=0 on cross-bucket raw_parity. In V819,
      Exp9687 separates same-length causal prefix invariance (bit-exact raw_parity=True) from cross-bucket metric invariance
      (top1>=0.95, mean_dNLL<=0.05, r>=0.99) and tests real compiled libggml-cuda.so runtime flags, and Exp9689 explicitly
      consumes mode=='single_pass_unchunked_n1024' (fixing V818 Exp9676's stale legacy mode strings).
    retire_if_same_verdict: true
  - experiment_id: exp9663-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V817, Exp9663 (results/experiment_9663_logit_runtime.json, sha256:e0748ae21d89564c147ed30bb98a66dc6cd3725d75c7f0c73f5207576e37ca4d)
      was pre-gate blocked solely because Exp9661 returned diagnosis_ready_score=0 due to multi-call chunk boundaries and
      the triangle-inequality CPU(c=1) vs CPU(c=128) gate bug. In V818, Exp9674 qualifies single-pass unchunked n_batch=1024,
      n_ubatch=1024 (zero chunk boundaries for all <=1024-token panel texts) against single-pass CPU(c=1024), unblocking Exp9676.
    retire_if_same_verdict: true
  - experiment_id: exp9650-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V816, this task was pre-emptively gate-blocked solely because Exp9647 (sha256:b9f9760478c51e0b663245accaa88c15311ba0168c96b6d49f48023b9ec7ee79)
      modified historical_contract_inputs.py and timed out on direct_importers (1800.08s, contract_ready_score=0), cascade-blocking
      Exp9648-Exp9658. In V817, Exp9660 keeps historical_contract_inputs.py read-only (mirroring V815 Exp9633's 26.7s pass),
      unlocking Exp9661 qwen35 chunk-parity diagnosis and downstream frozen Qwen3.8-27B collection and evaluation.
    retire_if_same_verdict: true
  - experiment_id: exp9637-logit-runtime
    verdict: complete_measured_frozen_logit_runtime_blocked
    addressed_by: In V815, Exp9637 (sha256:3aa1a1909f953d47c490f8c029268a46071df98ff21484774282e9749679f8c8) loaded unsloth/Qwen3.8-27B-GGUF
      Q4_K_M onto GPU0 and passed bit-exact context_reset and all 3 shard budgets, failing solely on qwen35 serial-vs-chunk128
      raw-logit parity (max_abs_error 0.7608..6.5525). In V816, Exp9648 isolates the exact hybrid Gated DeltaNet memory-clear
      / CUDA-graph / flash_attn / GEMV-vs-GEMM cause against a CPU reference anchor, and Exp9650 qualifies Exp9648's verified
      recommended_runtime_config with cross-prompt isolation.
    retire_if_same_verdict: true
  - experiment_id: exp9623-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V814, exp9623-logit-runtime cascade-skipped behind Exp9619's pre-unblock .git/index.lock pre-test timeout.
      In V815, the stale lock is cleared and Phase 1 (Exp9633-Exp9635) runs natively under VALIDATION GATE POLICY (current_milestone_only_v1),
      unblocking Phase 2-4 execution cleanly.
    retire_if_same_verdict: true
  - experiment_id: exp9609-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V813 (results/operational_retro_2026_11_813.json, sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb,
      experiments_completed=0, timing_integrity_mismatch=true), exp9609-logit-runtime cascade-skipped after ungated exp9605-contract
      retired on 3x 1200s sequential (-n 0) smart-subset pre-test timeouts caused by uncommitted V811-V812 test files. V814
      unblocks exp9619-contract via pre-activation checkpoint commit, lean <200-line v812_contract thin wrappers, and <180s
      owned tests so all downstream V814 gates evaluate against fresh V814 artifacts.
    retire_if_same_verdict: true
  - experiment_id: exp9595-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V812 (sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53, experiments_completed=0),
      exp9595-logit-runtime cascade-skipped after exp9591-contract and exp9593-forward-qualification retired. V813 unblocks
      Phase 1 via thin-wrapper v812_contract reuse, pre-activation checkpoint hygiene, and <180s owned tests before qualifying
      frozen unsloth/Qwen3.8-27B-GGUF forwards in Exp9609.
    retire_if_same_verdict: true
  - experiment_id: exp9581-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V811, Exp9581 cascade-skipped behind Exp9579 after Exp9577 timed out on unsplit owned_tests and 8-worker
      coverage-traced reporting shards. V812 unblocks Phase 1 via Exp9591-Exp9593 (split owned/contract shards, non-owning
      --no-cov, max_workers=12).
    retire_if_same_verdict: true
  - experiment_id: exp9567-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V810, exp9567-logit-runtime cascade-skipped because exp9565-forward-qualification pre-gate blocked on
      exp9564-union-remediation (sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4). Exp9578 closes
      all three Exp9564 scheduling/budget residuals and Exp9579 qualifies the three-lane clean-env union to unblock Exp9581.
    retire_if_same_verdict: true
  - experiment_id: exp9553-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: In V809, exp9553-logit-runtime was refused at conductor pre-gate solely because exp9551-forward-qualification
      returned forward_validation_ready_score=0 due to four mechanical union defects. In V810, Exp9564 closes all four Exp9551
      defects and Exp9565 runs the unified 8-worker LPT union to qualify forward_validation_ready_score=1 before Exp9567 launches.
    retire_if_same_verdict: true
  - experiment_id: exp9539-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V808, exp9539-logit-runtime cascade-skipped solely because exp9535-contract disqualified on 3 uncovered
      Attempt-1 CLI lines and Attempt-2 tail-straggler timeout despite passing 29/29 shards. Exp9549 enforces a <15s pre-flight
      100% CLI coverage gate, splits v808_contract into two 15-node shards, and schedules parallel shards LPT-first to unblock
      exp9553-logit-runtime.
    retire_if_same_verdict: true
  - experiment_id: exp9525-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V807, exp9525-logit-runtime cascade-skipped solely because exp9521-contract disqualified on direct_consumers_v790
      (test_victris_ensemble_selfplay_9286.py:269 still bundled in parallel_coverage). Exp9535 extracts all three legacy Victris
      files (9258, 9272, 9286) into serial_no_trace (29 shards total), unblocking Exp9536-Exp9537 and the Phase 2-4 human-panel
      pipeline.
    retire_if_same_verdict: true
  - experiment_id: exp9511-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: In V806, exp9511-logit-runtime cascade-skipped after exp9507-contract disqualified solely on 2 Victris shards
      run under 8-worker contention + coverage tracing. Exp9521 runs the 4 Victris shards serially without coverage tracing
      so all 23 consumer shards pass and unblock Phase 2-4.
    retire_if_same_verdict: true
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
  prompt: "CONTEXT:\nRetained Exp9774 (sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7) qualified\
    \ gpu1_fa_fp32_nographs_nb512 at L_pad=512 (0/200 canary glitches, 0.0 pad/3-process/dual-pass parity, pooled CPU r=0.9982..0.9996,\
    \ free_mb=7,474 MB resident on RTX 3090 GPU1). To unlock lettucedetect-acl (78.8 percent >512 tokens) and all cached long-form\
    \ synthesis corpora (EnokiQA, RAGTruth/Summary, lettucedetect-wikipedia, MuSR), Exp9981 qualifies Carnot's first L_pad=1024\
    \ deterministic dual-pass runtime on GPU1 using frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169,\
    \ generated_tokens=0, label_access_count=0).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/pad512_runtime_9774.py\
    \ (READ-ONLY passed V826 reference)\n- python/carnot/reporting/pad512_runtime_runner_9774.py (READ-ONLY)\n- python/carnot/reporting/pad512_runtime_worker_9774.py\
    \ (READ-ONLY)\n- scripts/experiments/experiment_9774_v826_pad512_runtime_determinism.py (READ-ONLY)\n- results/experiment_9774_v826_pad512_runtime_determinism.json\
    \ (READ-ONLY schema reference)\n\nTASK:\nQualify deterministic L_pad=1024 dual-pass inference on GPU1 (CUDA_VISIBLE_DEVICES=1\
    \ under exclusive GpuLease) in new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-pad1024-runtime-9981/spec.md\n\
    \   - python/carnot/reporting/pad1024_runtime_9981.py\n   - python/carnot/reporting/pad1024_runtime_runner_9981.py\n \
    \  - python/carnot/reporting/pad1024_runtime_worker_9981.py\n   - scripts/experiments/experiment_9981_v842_pad1024_runtime_determinism.py\n\
    \   - tests/python/test_v842_pad1024_runtime_9981.py\n2. Run a 2-rung ablation on GPU1 (rung 1: gpu1_fa_fp32_nographs_nb1024\
    \ with n_ctx=1024, n_batch=1024, flash_attn=True, GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, CUDA graphs disabled; rung 2 fallback\
    \ if rung 1 fails: gpu1_fa_default_nographs_nb1024) on deterministic public probes drawn from Exp9980 public_roster.json\
    \ (spanning 513..1024 tokens, label_access_count=0, generated_tokens=0).\n3. Verify ALL qualification gates mirroring\
    \ Exp9774:\n   - 200-step deterministic canary (0/200 glitches, max_abs_diff == 0.0)\n   - Pad invariance at L_pad=1024\
    \ (max_abs_diff == 0.0)\n   - 3 fresh-process parity (max_abs_diff == 0.0)\n   - Dual-pass conditional/unconditional isolation\
    \ across interleaved orderings (max_abs_diff == 0.0 -> dual_pass_isolation_ready_score=1)\n   - Scale-aware isolated CPU\
    \ reference parity (pooled Pearson r >= 0.99 across nll, entropy, marginal_energy, spill; relative_dNLL <= 0.05)\n   -\
    \ Zero OOMs with explicit task-linked gpu_telemetry (free_mb, used_mb, power_w, temperature_c, utilization_gpu_pct), gpu_monitor_available,\
    \ concurrent_model_count=1, runner_selection='single_gpu_leased_gpu1', and pinned GGUF/libggml SHA256 hashes.\n4. VALIDATION\
    \ GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created\
    \ or changed in milestone 2026.12.842 plus every existing test importing a changed module via AST import inspection. Never\
    \ modify python/carnot/reporting/historical_contract_inputs.py or any older milestone file.\n- Run repository health tests\
    \ ONLY AFTER all gating checks with a hard time limit (<=600s) and record required field health_run (what ran, every failure,\
    \ every timeout). A health_run result never alters a gate, verdict, or score.\n- Wall-clock timings are reported measurements\
    \ only (never pass/fail assertions, except the external Victris 1000 ms reply budget).\n- Unified verifier_check predicate\
    \ (required on every task, unit-tested across all 4 severity branches: clean -1, info-only 0, warning 1, critical 2):\
    \ pass iff not timed_out and loaded and max_severity <= 0 and warning_count == 0 and critical_count == 0 and all flags\
    \ have severity == 'info' and exit_code in (0, 1).\n- Strict mypy direct-import rule (fixing V840 Exp9961): import every\
    \ helper directly from its defining module (never access implicitly re-exported symbols on another milestone module).\
    \ Run mypy --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly with exit code 0.\n\
    - Explicitly assert milestone == '2026.12.842', exact task_id, and exact experiment_id in owned unit tests.\n- Emit target_model\
    \ provenance explicitly on every artifact, gate_policy = 'current_milestone_only_v1', verdict_class (closed enum: positive\
    \ | circular_positive | null | blocked | disqualified | partial — never use partial for external upstream blocks), honest_verdict,\
    \ gate_check_summary, rows, per_unit_rows, runner_identity, phase_timing_basis, and runner-entry append-only monotonic\
    \ phase_timings_s.\n\nCONCRETE STEPS:\n1. Initialize monotonic runner-entry phase clocks and emit a flushed startup progress\
    \ line.\n2. Read the Exp9774 files and write openspec/capabilities/v842-pad1024-runtime-9981/spec.md.\n3. Implement pad1024_runtime_9981.py,\
    \ runner, worker, and experiment script in <=200-line chunks using direct imports and unified verifier_check. Print a\
    \ flushed progress line after every chunk.\n4. Run live GPU1 qualification under GpuLease with flushed progress lines\
    \ before/after every model load, every 25 canary steps, each of the 3 fresh processes, dual-pass isolation, and the CPU\
    \ reference subprocess.\n5. Write tests/python/test_v842_pad1024_runtime_9981.py reaching 100.0 percent owned statement\
    \ coverage (asserting milestone=='2026.12.842', task_id, experiment_id, all 4 verifier_check branches, and fallback/tamper\
    \ logic).\n6. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py,\
    \ row lint, then bounded health_run (<=600s). Emit flushed progress lines before and after every check.\n- Emit a flushed\
    \ progress line (print(..., flush=True)) at every phase boundary, before and after every minute-scale call (model load,\
    \ GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop at least once every\
    \ 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines\
    \ across multiple tool calls, with a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed\
    \ so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second hard cap.\n\n\
    REQUIRED ARTIFACT FIELDS:\nexperiment_id (9981), task_id ('exp9981-pad1024-runtime-determinism'), milestone ('2026.12.842'),\
    \ gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, gpu_telemetry, gpu_monitor_available, concurrent_model_count\
    \ (1), runner_selection ('single_gpu_leased_gpu1'), pad1024_runtime_ready_score, dual_pass_isolation_ready_score, qualified_runtime_config_pad1024,\
    \ canary_glitch_count, pad_invariance_max_abs_diff, cross_process_max_abs_diff, dual_pass_isolation_max_abs_diff, cpu_reference_parity_summary,\
    \ oom_count, label_access_count (0), rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9981_v842_pad1024_runtime_determinism.py --date\
    \ {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9982-victris-upocp-olcp-cpc-shars
  title: 'Exp9982: Advance Victris FR-11 continuous self-learning to v43_exp9982 with Universal-Portfolio Parameter-Free OCP
    (UP-OCP, Liu et al. Feb 2026), Online Localized Conformal Prediction (OLCP, Lai et al. May 2026), Conformal Policy Control
    (CPC, Stanton et al. Aug 2026), Streaming Prefix-Drift Hallucination Guard (SHARS 2026), and 43-generation Conformal Elo
    (1000ms external budget only)'
  phase: 1
  track: self_learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 12
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9982_v842_victris_upocp_olcp_cpc_shars.json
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
  prompt: "CONTEXT:\nV841 Exp9968 (results/experiment_9968_v841_victris_counterfactual_cgm_ebr.json, sha256:1ad550a409e1e97e4330f8f95671bdb44f48e674c9c79a356293ccdaee3951e4)\
    \ passed cleanly offline (victris_v42_ready_score=1, verdict_class=null, max_tick_ms=0.6745, external_1000ms_budget_passed=true,\
    \ heldout_matches_played=0).\nV842 advances Victris FR-11 continuous self-learning from v42_exp9968 to v43_exp9982 by\
    \ integrating four newly verified 2026 arXiv online calibration and policy-control methods:\n1. Universal-Portfolio Parameter-Free\
    \ Online Conformal Prediction (UP-OCP, Liu et al., Feb 2026): parameter-free online coverage control mapped to a two-asset\
    \ universal portfolio recursion with no manual learning-rate schedule.\n2. Online Localized Conformal Prediction (OLCP,\
    \ Lai et al., May 2026): covariate-localized bandwidth expert aggregation handling non-exchangeable heterogeneous streams.\n\
    3. Conformal Policy Control (CPC, Stanton, Prinster et al., Aug 2026): safe reference-policy probabilistic regulator enforcing\
    \ finite-sample non-monotonic risk control.\n4. Streaming Prefix-Drift Hallucination Guard (SHARS / Streaming Long-CoT,\
    \ Jan & Jun 2026): cumulative prefix energy-drift monitor triggering early abstention/refinement before snowballing.\n\
    Keep offline null boundaries honest (verdict_class='null', arena_strength_established=false, heldout_matches_played=0\
    \ when optional arena-sim wheel is absent).\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/victris/victris_counterfactual_cgm_ebr_9968.py\
    \ (READ-ONLY passed V841 reference)\n- scripts/experiments/experiment_9968_v841_victris_counterfactual_cgm_ebr.py (READ-ONLY)\n\
    - tests/python/test_victris_counterfactual_cgm_ebr_9968.py (READ-ONLY)\n\nTASK:\nAdvance Victris FR-11 continuous self-learning\
    \ to v43_exp9982 in new V842-owned files only, under the external 1000 ms reply budget gate only.\n1. Create ONLY new\
    \ V842-owned files:\n   - openspec/capabilities/v842-victris-9982/spec.md\n   - python/carnot/victris/victris_upocp_olcp_cpc_shars_9982.py\n\
    \   - scripts/experiments/experiment_9982_v842_victris_upocp_olcp_cpc_shars.py\n   - tests/python/test_victris_upocp_olcp_cpc_shars_9982.py\n\
    2. Implement pure-Python deterministic controllers for UP-OCP, OLCP localized bandwidth aggregation, CPC safe-policy regulation,\
    \ SHARS cumulative prefix-drift guard, and 43-generation Conformal Elo; verify every tick obeys the external 1000 ms reply\
    \ budget; record per-generation rows.\n3. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute\
    \ every *_ready_score strictly from checks of code created or changed in milestone 2026.12.842 plus every existing test\
    \ importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (preventing V840 Exp9961 implicit re-exports): import every helper directly from its\
    \ defining module. Run mypy --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly\
    \ with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and exact experiment_id in owned unit\
    \ tests.\n- Per V841 operational retro (results/operational_retro_2026_12_841.json), emit fine-grained runner-entry append-only\
    \ monotonic phase_timings_s separating launch, input_load, compute/measurement, owned_gates, cold_replay, artifact_gates,\
    \ health_run, and publication, plus explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s) and task_clock_reference.\n\
    - Emit target_model provenance explicitly on every artifact, gate_policy = 'current_milestone_only_v1', verdict_class\
    \ (closed enum: positive | circular_positive | null | blocked | disqualified | partial — never use partial for external\
    \ upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\
    \nCONCRETE STEPS:\n1. Initialize fine-grained monotonic runner-entry phase clocks and emit a flushed startup progress\
    \ line.\n2. Read the V841 Victris reference files and write openspec/capabilities/v842-victris-9982/spec.md.\n3. Implement\
    \ victris_upocp_olcp_cpc_shars_9982.py and experiment_9982_v842_victris_upocp_olcp_cpc_shars.py in <=200-line chunks using\
    \ direct imports and unified verifier_check. Print flushed progress lines after each chunk and every 10 generations.\n\
    4. Write tests/python/test_victris_upocp_olcp_cpc_shars_9982.py reaching 100.0 percent owned statement coverage (asserting\
    \ milestone=='2026.12.842', exact task_id, exact experiment_id, all 4 verifier_check branches, 1000 ms budget enforcement,\
    \ and offline null boundary).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold replay,\
    \ adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before and after every\
    \ check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after every minute-scale\
    \ call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every long loop\
    \ at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines in chunks\
    \ of at most 200 lines across multiple tool calls, with a short progress message between calls.\n- Stop measurement by\
    \ 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second\
    \ hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9982), task_id ('exp9982-victris-upocp-olcp-cpc-shars'), milestone\
    \ ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, victris_v43_ready_score, external_1000ms_budget_passed, max_tick_ms,\
    \ arena_strength_established, heldout_matches_played, upocp_summary, olcp_summary, cpc_regulator_summary, shars_prefix_drift_summary,\
    \ conformal_elo_summary, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9982_v842_victris_upocp_olcp_cpc_shars.py --date\
    \ {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9983-acl-logits-a
  title: 'Exp9983: Collect deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & per-answer-token UTF-8 byte-offset
    contrastive energy, Semantic Energy (2508.14496), Spilled Energy (2602.18671), CGM, and entropy traces for lettucedetect-acl
    Shard A (0:280, 280 items = 560 live GPU1 forwards, 28 raw .npy pairs, 0.0 spot-check, unified verifier_check, task-linked
    GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9983_v842_acl_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9981-pad1024-runtime-determinism
    artifact_field: pad1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9980-acl-cohort-authority
    artifact_field: acl_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nCollect deterministic dual-pass L_pad=1024 logits from frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 under Exp9981's qualified L_pad=1024 runtime for Exp9980 lettucedetect-acl Shard A (items 0:280 of Exp9980 public_roster.json,\
    \ 280 items = 560 live GPU1 forwards, generated_tokens=0, label_access_count=0). Archive 28 raw float32 dual-pass .npy\
    \ logit pairs (every 10th item) and per-answer-token UTF-8 byte-offset contrastive energy, Semantic Energy free-energy/margin\
    \ (2508.14496), Spilled Energy (2602.18671), Contrastive Grounding Margin (CONCOR 2026), and entropy traces with ZERO\
    \ extra GPU passes so Exp9987-Exp9989 can score BOTH item-level verification and ground-truth character-span hallucination\
    \ localization. Additionally record per-token input-side evidence-alignment predictability (Yamada & Arase Aug 2026) and\
    \ gray-box top-k logit-margin stability (GURI Oct 2026) from the exact same frozen dual-pass logits with zero extra GPU\
    \ passes, and emit fine-grained subphase timings plus explicit task_timestamps and task_clock_reference per V841 operational\
    \ retro.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_logits_a_9954.py (READ-ONLY passed V840 shard\
    \ collector with unified verifier_check & GPU telemetry)\n- python/carnot/reporting/readme_logits_a_9903.py (READ-ONLY\
    \ passed V836 span byte-offset trace reference)\n- results/experiment_9980_v842_acl_cohort_authority.json (READ-ONLY public_roster_reference)\n\
    - results/experiment_9981_v842_pad1024_runtime_determinism.json (READ-ONLY qualified_runtime_config_pad1024)\n\nTASK:\n\
    Implement and execute lettucedetect-acl Shard A (0:280) collection on GPU1 (CUDA_VISIBLE_DEVICES=1 under exclusive GpuLease)\
    \ in new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-logits-a-9983/spec.md\n\
    \   - python/carnot/reporting/acl_logits_a_9983.py\n   - scripts/experiments/experiment_9983_v842_acl_logits_a.py\n  \
    \ - tests/python/test_v842_acl_logits_a_9983.py\n2. Authenticate Exp9980 public_roster.json and Exp9981 qualified_runtime_config_pad1024\
    \ by SHA256 before loading GPU1. Run 280 items (560 teacher-forced forwards, generated_tokens=0, label_access_count=0),\
    \ persist per-item checkpoint, 28 raw .npy pairs, and per-answer-token UTF-8 byte-offset trace sidecar (hashed by SHA256),\
    \ verify spot_check_max_abs_logit_error == 0.0, and log task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1,\
    \ runner_selection='single_gpu_leased_gpu1', and monotonic runner-entry phase_timings_s.\n3. VALIDATION GATE POLICY (gate_policy\
    \ = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.842 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840/V836 shard\
    \ references and write openspec/capabilities/v842-acl-logits-a-9983/spec.md.\n3. Implement acl_logits_a_9983.py and experiment_9983_v842_acl_logits_a.py\
    \ in <=200-line chunks using direct imports and unified verifier_check. Print a flushed progress line after each chunk.\n\
    4. Run live GPU1 shard collection under GpuLease, printing a flushed progress line before/after model load and every 20\
    \ items (<=60s heartbeat) plus spot-check completion.\n5. Write tests/python/test_v842_acl_logits_a_9983.py reaching 100.0\
    \ percent owned statement coverage (asserting milestone=='2026.12.842', task_id=='exp9983-acl-logits-a', experiment_id==9983,\
    \ all 4 verifier_check branches, and byte-offset alignment).\n6. Run owned pytest + coverage, ruff, format, strict mypy,\
    \ spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress\
    \ lines before and after every step.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary,\
    \ before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify),\
    \ and inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9983), task_id ('exp9983-acl-logits-a'),\
    \ milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens\
    \ (0), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ('single_gpu_leased_gpu1'), acl_logits_a_ready_score,\
    \ shard_item_count (280), total_live_forwards (560), raw_npy_pair_count (28), spot_check_max_abs_logit_error, label_access_count\
    \ (0), shard_features_reference, token_traces_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9983_v842_acl_logits_a.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9984-acl-logits-b
  title: 'Exp9984: Collect deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & per-answer-token UTF-8 byte-offset
    contrastive energy, Semantic Energy (2508.14496), Spilled Energy (2602.18671), CGM, and entropy traces for lettucedetect-acl
    Shard B (280:560, 280 items = 560 live GPU1 forwards, 28 raw .npy pairs, 0.0 spot-check, unified verifier_check, task-linked
    GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9984_v842_acl_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9981-pad1024-runtime-determinism
    artifact_field: pad1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9980-acl-cohort-authority
    artifact_field: acl_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nCollect deterministic dual-pass L_pad=1024 logits from frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 under Exp9981's qualified L_pad=1024 runtime for Exp9980 lettucedetect-acl Shard B (items 280:560 of Exp9980\
    \ public_roster.json, 280 items = 560 live GPU1 forwards, generated_tokens=0, label_access_count=0). Archive 28 raw float32\
    \ dual-pass .npy logit pairs (every 10th item) and per-answer-token UTF-8 byte-offset contrastive energy, Semantic Energy\
    \ free-energy/margin (2508.14496), Spilled Energy (2602.18671), Contrastive Grounding Margin (CONCOR 2026), and entropy\
    \ traces with ZERO extra GPU passes so Exp9987-Exp9989 can score BOTH item-level verification and ground-truth character-span\
    \ hallucination localization. Additionally record per-token input-side evidence-alignment predictability (Yamada & Arase\
    \ Aug 2026) and gray-box top-k logit-margin stability (GURI Oct 2026) from the exact same frozen dual-pass logits with\
    \ zero extra GPU passes, and emit fine-grained subphase timings plus explicit task_timestamps and task_clock_reference\
    \ per V841 operational retro.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_logits_b_9955.py (READ-ONLY\
    \ passed V840 shard collector with unified verifier_check & GPU telemetry)\n- python/carnot/reporting/readme_logits_b_9904.py\
    \ (READ-ONLY passed V836 span byte-offset trace reference)\n- results/experiment_9980_v842_acl_cohort_authority.json (READ-ONLY\
    \ public_roster_reference)\n- results/experiment_9981_v842_pad1024_runtime_determinism.json (READ-ONLY qualified_runtime_config_pad1024)\n\
    \nTASK:\nImplement and execute lettucedetect-acl Shard B (280:560) collection on GPU1 (CUDA_VISIBLE_DEVICES=1 under exclusive\
    \ GpuLease) in new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-logits-b-9984/spec.md\n\
    \   - python/carnot/reporting/acl_logits_b_9984.py\n   - scripts/experiments/experiment_9984_v842_acl_logits_b.py\n  \
    \ - tests/python/test_v842_acl_logits_b_9984.py\n2. Authenticate Exp9980 public_roster.json and Exp9981 qualified_runtime_config_pad1024\
    \ by SHA256 before loading GPU1. Run 280 items (560 teacher-forced forwards, generated_tokens=0, label_access_count=0),\
    \ persist per-item checkpoint, 28 raw .npy pairs, and per-answer-token UTF-8 byte-offset trace sidecar (hashed by SHA256),\
    \ verify spot_check_max_abs_logit_error == 0.0, and log task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1,\
    \ runner_selection='single_gpu_leased_gpu1', and monotonic runner-entry phase_timings_s.\n3. VALIDATION GATE POLICY (gate_policy\
    \ = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.842 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840/V836 shard\
    \ references and write openspec/capabilities/v842-acl-logits-b-9984/spec.md.\n3. Implement acl_logits_b_9984.py and experiment_9984_v842_acl_logits_b.py\
    \ in <=200-line chunks using direct imports and unified verifier_check. Print a flushed progress line after each chunk.\n\
    4. Run live GPU1 shard collection under GpuLease, printing a flushed progress line before/after model load and every 20\
    \ items (<=60s heartbeat) plus spot-check completion.\n5. Write tests/python/test_v842_acl_logits_b_9984.py reaching 100.0\
    \ percent owned statement coverage (asserting milestone=='2026.12.842', task_id=='exp9984-acl-logits-b', experiment_id==9984,\
    \ all 4 verifier_check branches, and byte-offset alignment).\n6. Run owned pytest + coverage, ruff, format, strict mypy,\
    \ spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress\
    \ lines before and after every step.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary,\
    \ before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify),\
    \ and inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9984), task_id ('exp9984-acl-logits-b'),\
    \ milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens\
    \ (0), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ('single_gpu_leased_gpu1'), acl_logits_b_ready_score,\
    \ shard_item_count (280), total_live_forwards (560), raw_npy_pair_count (28), spot_check_max_abs_logit_error, label_access_count\
    \ (0), shard_features_reference, token_traces_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9984_v842_acl_logits_b.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9985-acl-logits-c
  title: 'Exp9985: Collect deterministic dual-pass L_pad=1024 frozen Qwen3.8-27B logits & per-answer-token UTF-8 byte-offset
    contrastive energy, Semantic Energy (2508.14496), Spilled Energy (2602.18671), CGM, and entropy traces for lettucedetect-acl
    Shard C (560:840, 280 items = 560 live GPU1 forwards, 28 raw .npy pairs, 0.0 spot-check, unified verifier_check, task-linked
    GPU telemetry)'
  phase: 2
  track: verification
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 18
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9985_v842_acl_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9981-pad1024-runtime-determinism
    artifact_field: pad1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9980-acl-cohort-authority
    artifact_field: acl_cohort_authority_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nCollect deterministic dual-pass L_pad=1024 logits from frozen unsloth/Qwen3.8-27B-GGUF (Q4_K_M, sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169)\
    \ on GPU1 under Exp9981's qualified L_pad=1024 runtime for Exp9980 lettucedetect-acl Shard C (items 560:840 of Exp9980\
    \ public_roster.json, 280 items = 560 live GPU1 forwards, generated_tokens=0, label_access_count=0). Archive 28 raw float32\
    \ dual-pass .npy logit pairs (every 10th item) and per-answer-token UTF-8 byte-offset contrastive energy, Semantic Energy\
    \ free-energy/margin (2508.14496), Spilled Energy (2602.18671), Contrastive Grounding Margin (CONCOR 2026), and entropy\
    \ traces with ZERO extra GPU passes so Exp9987-Exp9989 can score BOTH item-level verification and ground-truth character-span\
    \ hallucination localization. Additionally record per-token input-side evidence-alignment predictability (Yamada & Arase\
    \ Aug 2026) and gray-box top-k logit-margin stability (GURI Oct 2026) from the exact same frozen dual-pass logits with\
    \ zero extra GPU passes, and emit fine-grained subphase timings plus explicit task_timestamps and task_clock_reference\
    \ per V841 operational retro.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_logits_c_9956.py (READ-ONLY\
    \ passed V840 shard collector with unified verifier_check & GPU telemetry)\n- python/carnot/reporting/readme_logits_c_9905.py\
    \ (READ-ONLY passed V836 span byte-offset trace reference)\n- results/experiment_9980_v842_acl_cohort_authority.json (READ-ONLY\
    \ public_roster_reference)\n- results/experiment_9981_v842_pad1024_runtime_determinism.json (READ-ONLY qualified_runtime_config_pad1024)\n\
    \nTASK:\nImplement and execute lettucedetect-acl Shard C (560:840) collection on GPU1 (CUDA_VISIBLE_DEVICES=1 under exclusive\
    \ GpuLease) in new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-logits-c-9985/spec.md\n\
    \   - python/carnot/reporting/acl_logits_c_9985.py\n   - scripts/experiments/experiment_9985_v842_acl_logits_c.py\n  \
    \ - tests/python/test_v842_acl_logits_c_9985.py\n2. Authenticate Exp9980 public_roster.json and Exp9981 qualified_runtime_config_pad1024\
    \ by SHA256 before loading GPU1. Run 280 items (560 teacher-forced forwards, generated_tokens=0, label_access_count=0),\
    \ persist per-item checkpoint, 28 raw .npy pairs, and per-answer-token UTF-8 byte-offset trace sidecar (hashed by SHA256),\
    \ verify spot_check_max_abs_logit_error == 0.0, and log task-linked gpu_telemetry, gpu_monitor_available, concurrent_model_count=1,\
    \ runner_selection='single_gpu_leased_gpu1', and monotonic runner-entry phase_timings_s.\n3. VALIDATION GATE POLICY (gate_policy\
    \ = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.842 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840/V836 shard\
    \ references and write openspec/capabilities/v842-acl-logits-c-9985/spec.md.\n3. Implement acl_logits_c_9985.py and experiment_9985_v842_acl_logits_c.py\
    \ in <=200-line chunks using direct imports and unified verifier_check. Print a flushed progress line after each chunk.\n\
    4. Run live GPU1 shard collection under GpuLease, printing a flushed progress line before/after model load and every 20\
    \ items (<=60s heartbeat) plus spot-check completion.\n5. Write tests/python/test_v842_acl_logits_c_9985.py reaching 100.0\
    \ percent owned statement coverage (asserting milestone=='2026.12.842', task_id=='exp9985-acl-logits-c', experiment_id==9985,\
    \ all 4 verifier_check branches, and byte-offset alignment).\n6. Run owned pytest + coverage, ruff, format, strict mypy,\
    \ spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress\
    \ lines before and after every step.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary,\
    \ before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify),\
    \ and inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9985), task_id ('exp9985-acl-logits-c'),\
    \ milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']), inference_substrate_class ('model_load_no_generation'), generated_tokens\
    \ (0), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection ('single_gpu_leased_gpu1'), acl_logits_c_ready_score,\
    \ shard_item_count (280), total_live_forwards (560), raw_npy_pair_count (28), spot_check_max_abs_logit_error, label_access_count\
    \ (0), shard_features_reference, token_traces_reference, raw_npy_manifest_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9985_v842_acl_logits_c.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9986-acl-admission
  title: 'Exp9986: Admit all 840 unexposed lettucedetect-acl L_pad=1024 dual-pass items across Shards A/B/C (Exp9983-Exp9985),
    cold-recompute all 84 raw .npy pairs in float64 (diff<=1e-12), verify UTF-8 byte-offset token traces, derive symmetric
    CGM + Semantic-Energy + Spilled-Energy + CORTEX + free-energy-dispersion features with zero label access, and publish
    hashed static/online/trace views'
  phase: 2
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9986_v842_acl_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9980-acl-cohort-authority
    artifact_field: acl_cohort_authority_ready_score
    op: ==
    value: 1
  - upstream: exp9983-acl-logits-a
    artifact_field: acl_logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9984-acl-logits-b
    artifact_field: acl_logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9985-acl-logits-c
    artifact_field: acl_logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nAdmit all 840 lettucedetect-acl L_pad=1024 items collected across Exp9983 (0:280), Exp9984 (280:560),\
    \ and Exp9985 (560:840) with zero TEST300 label or span access (label_access_count=0). Cold-recompute all 84 raw dual-pass\
    \ .npy logit pairs in float64 (verifying max_abs_recompute_diff <= 1e-12), verify UTF-8 byte-offset token trace continuity\
    \ across all 840 items, derive symmetric Contrastive Grounding Margin (CONCOR 2026) + Semantic Energy (2508.14496) + Spilled\
    \ Energy (2602.18671) + CORTEX contextual-residual + free-energy dispersion (2606.19404) features, and publish hashed\
    \ TRAIN300 / CAL240 / TEST300, STREAM300 (10 balanced blocks of 30), and per-token trace views. Also compute cumulative\
    \ prefix-energy drift diagnostics (SHARS / Streaming Long-CoT 2026) and gray-box margin stability (GURI Oct 2026) from\
    \ the admitted dual-pass token traces with zero label access, and emit fine-grained subphase timings plus explicit task_timestamps\
    \ and task_clock_reference.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_admission_9957.py (READ-ONLY\
    \ passed V840 reference)\n- python/carnot/reporting/readme_admission_9906.py (READ-ONLY passed V836 span-trace admission\
    \ reference)\n- results/experiment_9980_v842_acl_cohort_authority.json (READ-ONLY)\n- results/experiment_9983_v842_acl_logits_a.json\
    \ through results/experiment_9985_v842_acl_logits_c.json (READ-ONLY)\n\nTASK:\nImplement and run clean 840-item lettucedetect-acl\
    \ admission in new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-admission-9986/spec.md\n\
    \   - python/carnot/reporting/acl_admission_9986.py\n   - scripts/experiments/experiment_9986_v842_acl_admission.py\n\
    \   - tests/python/test_v842_acl_admission_9986.py\n2. Authenticate Exp9980 and Exp9983-Exp9985 SHA256 hashes, verify\
    \ complete disjoint 840-item coverage, recompute all 84 raw .npy pairs in float64 (diff <= 1e-12), validate UTF-8 byte-offset\
    \ token traces, build symmetric energy vs probability feature matrices (including CGM energy vs CGM probability control)\
    \ with zero NaN/Inf and label_access_count=0, and emit explicit target_model provenance.\n3. VALIDATION GATE POLICY (gate_policy\
    \ = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.842 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840/V836 admission\
    \ references and write openspec/capabilities/v842-acl-admission-9986/spec.md.\n3. Implement acl_admission_9986.py and\
    \ experiment_9986_v842_acl_admission.py in <=200-line chunks using direct imports and unified verifier_check. Print flushed\
    \ progress lines after each chunk and every 14 raw .npy pairs recomputed.\n4. Write tests/python/test_v842_acl_admission_9986.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.842', task_id, experiment_id, all 4 verifier_check\
    \ branches, and recompute/tamper checks).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold\
    \ replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before and after\
    \ every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after every\
    \ minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every\
    \ long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines\
    \ in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n- Stop measurement\
    \ by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second\
    \ hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9986), task_id ('exp9986-acl-admission'), milestone ('2026.12.842'),\
    \ gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]),\
    \ inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s,\
    \ task_timestamps, task_clock_reference, acl_admission_ready_score, admitted_item_count (840), recomputed_raw_pair_count\
    \ (84), max_abs_recompute_diff, token_trace_verified_count (840), label_access_count (0), admitted_dataset_reference,\
    \ static_view_reference, online_stream_view_reference, token_trace_view_reference, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9986_v842_acl_admission.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9987-acl-prospective-energy
  title: 'Exp9987: Fit and seal 22 prospective lettucedetect-acl long-form item arms (10 in-domain incl. localized_contrastive_energy,
    probability_length_rich, symmetric cgm_semantic_energy vs cgm_prob_control, touckan_energy [2610.29909], kan_tsl_energy,
    svgp_kan_energy, combined_rich, legacy_raw_energy, length_only + 12 unchanged zero-shot heads from all 11 retained upstream
    authorities) plus token/span localization heads on TRAIN300/CAL240 with Pure-CAL240 FST-CP/CiteGuard Span-FDR/HG-CRC/DS-CP/CSA/CLIFT/e-Closure'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9987_v842_acl_prospective_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9986-acl-admission
    artifact_field: acl_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v840_mmlupro_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v838_nlifever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v837_tool_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v834_gsmplus_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v833_prmbench_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v831_fever_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v830_qa_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v829_dialogue_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v828_general_heads_retained_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nFulfill the Energy-Based Calibrated-Decision Training Floor on admitted lettucedetect-acl TRAIN300/CAL240\
    \ (Exp9986) strictly before TEST300 label or span access (label_access_count=0 on TEST300). Fit and seal 22 prospective\
    \ item arms (10 in-domain arms including canonical localized_contrastive_energy, probability_length_rich, symmetric cgm_semantic_energy\
    \ vs cgm_prob_control, touckan_energy [arXiv:2610.29909], kan_tsl_energy, svgp_kan_energy, combined_rich, legacy_raw_energy,\
    \ length_only, plus 12 unchanged zero-shot transfer heads loaded from all 11 retained passed upstream authorities Exp9958\
    \ through Exp9799 — specifically enabling the regime-vs-family transfer test V835 HaluEval/summarization vs V836 lettucedetect-readme)\
    \ AND frozen TRAIN300-only token/span localization heads (contrastive energy vs probability/entropy). Calibrate Lane A\
    \ (SAFER/SCoRE/SCRC), Lane B1 (Pure-CAL240 Primary-First FST-CP with q_start=0.15, n_min=29, alpha=0.10/0.20/0.40 + Multi-Alpha\
    \ Monotonicity nesting check), Lane B2 (length-tertile HG-CRC + DS-CP + CSA + CLIFT + CiteGuard 120-null item & token-level\
    \ BH-FDR / BY sensitivity), and Lane B3 (e-Closure) strictly on TRAIN300/CAL240. Also include cumulative prefix-energy\
    \ drift diagnostics (SHARS 2026) and input-side evidence-alignment token predictability (Yamada & Arase Aug 2026) inside\
    \ the sealed token/span localization audit strictly before TEST300 access, and emit fine-grained subphase timings plus\
    \ explicit task_timestamps and task_clock_reference.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_prospective_energy_9958.py\
    \ (READ-ONLY passed V840 21-arm + TOUCKAN + Monotonicity reference)\n- python/carnot/reporting/readme_prospective_energy_9907.py\
    \ (READ-ONLY passed V836 token/span localization + CiteGuard Span-FDR reference)\n- results/experiment_9986_v842_acl_admission.json\
    \ (READ-ONLY)\n\nTASK:\nFit, calibrate, and seal all 22 item arms + token/span localization heads on TRAIN300/CAL240 in\
    \ new V842-owned files only, keeping TEST300 labels and spans strictly untouched.\n1. Create ONLY new V842-owned files:\n\
    \   - openspec/capabilities/v842-acl-prospective-energy-9987/spec.md\n   - python/carnot/reporting/acl_prospective_energy_9987.py\n\
    \   - scripts/experiments/experiment_9987_v842_acl_prospective_energy.py\n   - tests/python/test_v842_acl_prospective_energy_9987.py\n\
    2. Keep every zero-shot transfer head's parameters strictly unchanged (fitted_heads_parameters_unchanged=true); use 5-fold\
    \ OOF TRAIN300 temperature scaling so CAL240 stays strictly pure; seal fitted_heads.json, token_heads.json, and prediction_seal.json\
    \ by SHA256.\n3. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every *_ready_score strictly\
    \ from checks of code created or changed in milestone 2026.12.842 plus every existing test importing a changed module\
    \ via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any older milestone\
    \ file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and record required\
    \ field health_run (what ran, every failure, every timeout). A health_run result never alters a gate, verdict, or score.\n\
    - Wall-clock timings are reported measurements only (never pass/fail assertions, except the external Victris 1000 ms reply\
    \ budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4 severity branches: clean\
    \ -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity <= 0 and warning_count ==\
    \ 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n- Strict mypy direct-import\
    \ rule (fixing V840 Exp9961): import every helper directly from its defining module (never access implicitly re-exported\
    \ symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports\
    \ cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and exact experiment_id in\
    \ owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy = 'current_milestone_only_v1',\
    \ verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified | partial — never use partial\
    \ for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows, runner_identity, phase_timing_basis,\
    \ and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1. Initialize monotonic runner-entry phase\
    \ clocks and emit a flushed startup progress line.\n2. Read the V840 and V836 references and write openspec/capabilities/v842-acl-prospective-energy-9987/spec.md.\n\
    3. Implement acl_prospective_energy_9987.py and experiment_9987_v842_acl_prospective_energy.py in <=200-line chunks using\
    \ direct imports and unified verifier_check. Print flushed progress lines after each chunk, after in-domain fitting, after\
    \ 11-source transfer scoring, after token/span head fitting, and after Pure-CAL240 calibration.\n4. Write tests/python/test_v842_acl_prospective_energy_9987.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.842', task_id, experiment_id, all 4 verifier_check\
    \ branches, zero TEST300 access, and unchanged transfer weights).\n5. Run owned pytest + coverage, ruff, format, strict\
    \ mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress\
    \ lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary,\
    \ before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify),\
    \ and inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9987), task_id ('exp9987-acl-prospective-energy'),\
    \ milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, acl_static_predictions_ready_score, item_head_count (22), token_head_count,\
    \ fitted_heads_parameters_unchanged (true), test300_label_access_count (0), test300_span_access_count (0), fitted_heads_reference,\
    \ token_heads_reference, prediction_seal_reference, pure_cal240_calibration_summary, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9987_v842_acl_prospective_energy.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9988-acl-shifted-self-learning
  title: 'Exp9988: Run TAUTOLOGY-clean cross-regime FR-11 shifted continuous self-learning (V835 HaluEval/summarization long-form
    synthesis prior vs V836 lettucedetect-readme same-family shorter prior -> lettucedetect-acl STREAM300, 10 delayed blocks
    of 30) with KAN-CL (2605.12306), Counterfactual IPW-OCP & Corrupted-Feedback OCP diagnostic shadows, real E2E-020 exit-73
    recovery (0.0 diff), and non-interfering V842 + V840-V825 shadows'
  phase: 3
  track: self-learning
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 15
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9988_v842_acl_shifted_self_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9986-acl-admission
    artifact_field: acl_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v835_summ_heads_retained_score
    op: ==
    value: 1
  - upstream: exp9979-contract
    artifact_field: v836_readme_heads_retained_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nRun TAUTOLOGY-clean causal delayed-block FR-11 continuous self-learning across lettucedetect-acl STREAM300\
    \ (10 balanced blocks of 30 items from Exp9986, strictly zero TEST300 label access), directly testing whether same-regime\
    \ long-form warm-start (V835 Exp9894 HaluEval/summarization, sha256:f76338b306abed9f4450b22324990574786a334d33fdfec4c8c11139a9fddf12)\
    \ outperforms same-family shorter warm-start (V836 Exp9907 lettucedetect-readme, sha256:6c22ae7a85657b94843afb5c8e52b1e819340248b918dbfab84750e4317d12a6)\
    \ under continuous online adaptation. Include KAN-CL (2605.12306), non-interfering Counterfactual IPW-OCP (2026) and Corrupted-Feedback\
    \ OCP (May 2026) diagnostic shadows, real fresh-subprocess E2E-020 exit-73 crash/restart recovery (verifying exact 0.0\
    \ diff), and non-interfering V842 + V840-V825 shadows. Maintain strict local helper isolation (ZERO import of acl_prospective_energy_9987.py).\
    \ Also log non-interfering diagnostic shadows for Universal-Portfolio Parameter-Free OCP (UP-OCP, Liu et al. Feb 2026)\
    \ and Online Localized Conformal Prediction (OLCP, Lai et al. May 2026) alongside Counterfactual IPW-OCP and Corrupted-Feedback\
    \ OCP without altering confirmatory decisions, and emit fine-grained subphase timings plus explicit task_timestamps and\
    \ task_clock_reference.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_shifted_self_learning_9959.py\
    \ (READ-ONLY passed TAUTOLOGY-clean V840 reference)\n- python/carnot/reporting/readme_shifted_self_learning_9908.py (READ-ONLY\
    \ passed V836 reference)\n- results/experiment_9986_v842_acl_admission.json (READ-ONLY)\n\nTASK:\nImplement and run TAUTOLOGY-clean\
    \ delayed-block FR-11 shifted self-learning on lettucedetect-acl STREAM300 in new V842-owned files only.\n1. Create ONLY\
    \ new V842-owned files:\n   - openspec/capabilities/v842-acl-shifted-self-learning-9988/spec.md\n   - python/carnot/reporting/acl_shifted_self_learning_9988.py\n\
    \   - scripts/experiments/experiment_9988_v842_acl_shifted_self_learning.py\n   - tests/python/test_v842_acl_shifted_self_learning_9988.py\n\
    2. Authenticate Exp9986, Exp9894 (V835 Summ prior), and Exp9907 (V836 README prior) by SHA256; run strictly causal block-by-block\
    \ adaptation (predict block t BEFORE observing block t labels); compare adaptive_localized_energy (Summ warm-start), adaptive_readme_warm_localized_energy\
    \ (README warm-start), adaptive_kan_cl_refit, adaptive_readme_kan_cl_refit, adaptive_probability_length_rich, adaptive_readme_probability_length_rich,\
    \ frozen_summ_prior, and frozen_readme_prior; avoid top-level float-equal tautology collisions; seal TEST300 online predictions\
    \ by SHA256 strictly before TEST300 opening.\n3. Verify real fresh-subprocess E2E-020 exit-73 crash-and-resume parity\
    \ (resume_max_abs_diff == 0.0).\n4. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n- Compute every\
    \ *_ready_score strictly from checks of code created or changed in milestone 2026.12.842 plus every existing test importing\
    \ a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py or any\
    \ older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s) and\
    \ record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840/V836 references\
    \ and write openspec/capabilities/v842-acl-shifted-self-learning-9988/spec.md.\n3. Implement acl_shifted_self_learning_9988.py\
    \ and experiment_9988_v842_acl_shifted_self_learning.py in <=200-line chunks using direct imports, zero Exp9987 import,\
    \ and unified verifier_check. Print flushed progress lines after each chunk, after each of the 10 stream blocks, and before/after\
    \ the E2E-020 crash-recovery subprocess.\n4. Write tests/python/test_v842_acl_shifted_self_learning_9988.py reaching 100.0\
    \ percent owned statement coverage (asserting milestone=='2026.12.842', task_id, experiment_id, all 4 verifier_check branches,\
    \ zero Exp9987 import, causality, and exit-73 resume).\n5. Run owned pytest + coverage, ruff, format, strict mypy, spec\
    \ coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines\
    \ before and after every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before\
    \ and after every minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify),\
    \ and inside every long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer\
    \ than 200 lines in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n\
    - Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication\
    \ inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9988), task_id ('exp9988-acl-shifted-self-learning'),\
    \ milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model,\
    \ MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle (false), runner_identity, phase_timing_basis,\
    \ phase_timings_s, task_timestamps, task_clock_reference, acl_online_predictions_ready_score, stream_block_count (10),\
    \ test300_label_access_count (0), e2e020_exit73_resume_max_abs_diff (0.0), counterfactual_ipw_ocp_shadow_summary, corrupted_feedback_ocp_shadow_summary,\
    \ online_prediction_seal_reference, rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root}\
    \ && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9988_v842_acl_shifted_self_learning.py --date\
    \ {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9989-acl-decision-audit
  title: 'Exp9989: Authenticate Exp9987/Exp9988 seals, open Exp9980 lettucedetect-acl TEST300 labels & character spans once
    (N=300, 10,000 paired bootstrap draws, seed=9980), audit Long-Form GAP-ORACLE-DISTINCT, symmetric CGM energy vs prob control,
    TOUCKAN vs KAN-TSL, token/span localization + CiteGuard Span-FDR, 11-source transfer (Summ vs README), shifted self-learning,
    AND 12-benchmark Mycelium k=3 long-form synthesis meta-update (N=3,500)'
  phase: 3
  track: verification
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9989_v842_acl_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9986-acl-admission
    artifact_field: acl_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9987-acl-prospective-energy
    artifact_field: acl_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9988-acl-shifted-self-learning
    artifact_field: acl_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nAuthenticate Exp9987 static/token seals and Exp9988 online seals strictly BEFORE opening Exp9980 lettucedetect-acl\
    \ TEST300 labels and character spans ONCE (N=300, 10,000 paired bootstrap draws, seed=9980, verifier_is_oracle=false).\
    \ Audit every pre-registered contrast honestly (win, loss, or null — never relabel an honest null as a win):\n1. Primary\
    \ GAP-ORACLE-DISTINCT contrast: localized_contrastive_energy vs probability_length_rich (AUROC & Brier with CI95, plus\
    \ official-test-78 vs disjoint-222 subgroup diagnostic and length-tertile breakdown).\n2. Secondary contrasts: symmetric\
    \ cgm_semantic_energy vs cgm_prob_control, touckan_energy vs kan_tsl_energy, combined_rich vs probability_length_rich,\
    \ and regime-vs-family zero-shot transfer (V835 HaluEval/summarization vs V836 lettucedetect-readme across all 11 retained\
    \ sources).\n3. Ground-truth token/span hallucination localization (AUROC, AUPRC, span-F1, CiteGuard Span-FDR at alpha=0.10/0.20)\
    \ on long-form scientific answers.\n4. Conformal certification on Pure-CAL240 (Primary-First FST-CP at alpha=0.10/0.20/0.40\
    \ + Multi-Alpha Monotonicity nesting + HG-CRC + DS-CP + CSA + CLIFT + e-Closure).\n5. Online shifted self-learning contrasts\
    \ (Summ-warm vs README-warm vs matched online control).\n6. **12-Benchmark Mycelium Meta-Update (N=3,500):** Read V840\
    \ Exp9963 (sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc, 11 benchmarks, N=3,200) read-only\
    \ by SHA256 and append lettucedetect-acl to recompute DerSimonian-Laird random-effects pooled deltas overall (k=12) and\
    \ specifically for Mycelium 'grounded long-form synthesis' (k=2 -> k=3: dialogue, summ, acl) with leave-one-benchmark-out\
    \ sensitivity and zero re-fitting. Also evaluate Yamada & Arase (Aug 2026) input-side evidence-alignment span localization,\
    \ GURI (Oct 2026) margin stability, and SHARS (2026) cumulative prefix-drift diagnostics alongside the confirmatory TEST300\
    \ item/span and 12-benchmark Mycelium k=3 (N=3,500) meta-update, and emit fine-grained subphase timings plus explicit\
    \ task_timestamps and task_clock_reference.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_decision_audit_9960.py\
    \ (READ-ONLY passed V840 audit reference)\n- python/carnot/reporting/readme_decision_audit_9909.py (READ-ONLY passed V836\
    \ token/span audit reference)\n- python/carnot/reporting/eleven_benchmark_regime_synthesis_9963.py (READ-ONLY passed V840\
    \ DerSimonian-Laird synthesis reference)\n- results/experiment_9963_v840_eleven_benchmark_regime_synthesis.json (READ-ONLY)\n\
    \nTASK:\nImplement and execute the one-shot sealed TEST300 item/span audit + 12-benchmark Mycelium k=3 meta-update in\
    \ new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-decision-audit-9989/spec.md\n\
    \   - python/carnot/reporting/acl_decision_audit_9989.py\n   - scripts/experiments/experiment_9989_v842_acl_decision_audit.py\n\
    \   - tests/python/test_v842_acl_decision_audit_9989.py\n2. Record monotonic authentication timestamp strictly before\
    \ label/span open timestamp; emit all 300 per-unit rows carrying item metrics and span localization metrics; declare verdict_class='positive'\
    \ ONLY if pre-registered primary criteria pass cleanly, otherwise 'null'.\n3. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n\
    - Compute every *_ready_score strictly from checks of code created or changed in milestone 2026.12.842 plus every existing\
    \ test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840 and V836\
    \ references and write openspec/capabilities/v842-acl-decision-audit-9989/spec.md.\n3. Implement acl_decision_audit_9989.py\
    \ and experiment_9989_v842_acl_decision_audit.py in <=200-line chunks using direct imports and unified verifier_check.\
    \ Print flushed progress lines after each chunk, after seal authentication, after 10k item bootstrap, after token/span\
    \ audit, and after 12-benchmark Mycelium meta-update.\n4. Write tests/python/test_v842_acl_decision_audit_9989.py reaching\
    \ 100.0 percent owned statement coverage (asserting milestone=='2026.12.842', task_id, experiment_id, all 4 verifier_check\
    \ branches, pre-open seal authentication, and 12-benchmark DerSimonian-Laird math).\n5. Run owned pytest + coverage, ruff,\
    \ format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s).\
    \ Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (9989), task_id ('exp9989-acl-decision-audit'), milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'),\
    \ verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'),\
    \ verifier_is_oracle (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference,\
    \ acl_audit_complete_score, prospective_energy_increment_score, independent_generalization_score, shifted_learning_signal_score,\
    \ pure_cal_primary_fst_certified_alpha01_score, token_localization_summary, seals_authenticated_before_label_open (true),\
    \ test300_label_open_count (1), test_sample_size (300), bootstrap_draws (10000), static_arm_metrics, paired_bootstrap_contrasts,\
    \ cgm_secondary_contrast, touckan_vs_kantsl_contrast, regime_vs_family_transfer_contrast, online_arm_metrics, online_bootstrap_contrasts,\
    \ pure_cal240_primary_first_fst_cp_test300, multialpha_monotonicity_test300, twelve_benchmark_mycelium_meta_update, rows,\
    \ per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9989_v842_acl_decision_audit.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9990-acl-complete-cost
  title: 'Exp9990: Benchmark qualified native flash_attn=True L_pad=1024 complete-service cost on lettucedetect-acl across
    3 fresh GPU1 processes (first 100 sealed TEST300 items, 0.0 drift, 100% native parity, fixing V840 Exp9961 strict-mypy
    direct-import bug, controlled shared-prep A/B 0.0 diff, task-linked GPU telemetry & runner-entry phase spans), measure
    V842 overhead, and map 2026 HW/Rust leads'
  phase: 4
  track: infrastructure
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 20
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9990_v842_acl_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - unsloth/Qwen3.8-27B-GGUF
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9981-pad1024-runtime-determinism
    artifact_field: pad1024_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9987-acl-prospective-energy
    artifact_field: acl_static_predictions_ready_score
    op: ==
    value: 1
  - upstream: exp9988-acl-shifted-self-learning
    artifact_field: acl_online_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nIn V840, Exp9961 (sha256:dd6e44a85cc0cbf7452617448e0b8b5de9d7e2d78a3d427b3f200b35b4d5db94) passed 100\
    \ percent of its GPU1 complete-service checks (600 live forwards, 0.0 cross-process drift, 5.55e-16 native parity, 100\
    \ percent decision parity, prep_reuse_max_abs_diff=0.0 saving 0.231s, 100.0 percent owned coverage) and disqualified SOLELY\
    \ on mypy --strict because mmlupro_complete_cost_9961.py:285 accessed implicitly re-exported dialogue_complete_cost_9815.code_importers.\
    \ Exp9990 fixes that defect mechanically by importing code_importers directly from its defining module, qualifies native\
    \ L_pad=1024 complete-service cost on the first 100 sealed lettucedetect-acl TEST300 items across 3 fresh GPU1 processes\
    \ (600 live forwards, generated_tokens=0, label_access_count=0), verifies 0.0 cross-process drift, <=1e-6 native parity,\
    \ 100 percent decision parity, controlled shared-prep A/B (0.0 diff), frozen-LLM Amdahl ceilings, task-linked gpu_telemetry,\
    \ and updates the 2026 external hardware/Rust operation map (adding Onsager-Corrected Parallel FPGA Annealing arXiv:2610.13368,\
    \ Higher-Order PUBO Versal FPGA Ising arXiv:2610.40522, KANELÉ FPGA'26 Best Paper, 2512.18921, KA-CIM 2026, srigas/jaxKAN,\
    \ stergiosba/kanx, VlaDexa/burn-efficient-kan, Extropic Z1/THRML/Torx/Thermalizers, Logical Intelligence Kona 1.0/Aleph;\
    \ zero local speedup claims). Extend the external 2026 hardware/constraint-solver map to include KLIMA RCAM/Hopfield SAT\
    \ (arXiv:2501.07733), neural SAT continuous MaxSAT relaxations (2504.01173), and GNN-SAT WL bounds (2602.08745) alongside\
    \ 2610.13368 Onsager FPGA, 2610.40522 PUBO Versal FPGA, KANELE, Extropic Z1/THRML/Torx/Thermalizers, and Logical Intelligence\
    \ Kona 1.0/Aleph (zero local speedup claims), and emit fine-grained subphase timings plus explicit task_timestamps and\
    \ task_clock_reference.\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/mmlupro_complete_cost_9961.py (READ-ONLY\
    \ V840 diagnostic reference — FIX the line 285 implicit re-export import of code_importers!)\n- python/carnot/reporting/readme_complete_cost_9910.py\
    \ (READ-ONLY passed V836 span-trace complete-cost reference)\n- results/experiment_9981_v842_pad1024_runtime_determinism.json\
    \ (READ-ONLY)\n- results/experiment_9987_v842_acl_prospective_energy.json (READ-ONLY)\n- results/experiment_9988_v842_acl_shifted_self_learning.json\
    \ (READ-ONLY)\n\nTASK:\nImplement and qualify native L_pad=1024 complete-service cost on lettucedetect-acl in new V842-owned\
    \ files only, ensuring mypy --strict passes cleanly with exit code 0.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-complete-cost-9990/spec.md\n\
    \   - python/carnot/reporting/acl_complete_cost_9990.py\n   - scripts/experiments/experiment_9990_v842_acl_complete_cost.py\n\
    \   - tests/python/test_v842_acl_complete_cost_9990.py\n2. Import code_importers directly from its defining module (NEVER\
    \ via dialogue_complete_cost_9815 or another reporting module); verify 3 fresh GPU1 processes (alternating uncached/reused/uncached\
    \ shared-prep A/B, 0.0 diff), log gpu_telemetry, gpu_monitor_available, concurrent_model_count=1, runner_selection='single_gpu_leased_gpu1',\
    \ runner-entry monotonic phase_timings_s, task_timestamps, task_clock_reference, frozen-LLM Amdahl ceilings, and external\
    \ hardware/Rust map with zero local speedup claims.\n3. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n\
    - Compute every *_ready_score strictly from checks of code created or changed in milestone 2026.12.842 plus every existing\
    \ test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840 and V836\
    \ references (confirming the defining module of code_importers) and write openspec/capabilities/v842-acl-complete-cost-9990/spec.md.\n\
    3. Implement acl_complete_cost_9990.py and experiment_9990_v842_acl_complete_cost.py in <=200-line chunks using direct\
    \ imports and unified verifier_check. Run strict mypy immediately after coding to confirm zero errors before GPU execution.\
    \ Print flushed progress lines after each chunk.\n4. Execute the 3 fresh GPU1 processes under GpuLease (200 forwards per\
    \ process, 600 total), printing flushed progress lines before/after each process load and every 20 items.\n5. Write tests/python/test_v842_acl_complete_cost_9990.py\
    \ reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.842', task_id, experiment_id, all 4 verifier_check\
    \ branches, and strict mypy cleanliness).\n6. Run owned pytest + coverage, ruff, format, strict mypy, spec coverage, cold\
    \ replay, adversarial_verify.py, row lint, then bounded health_run (<=600s). Print flushed progress lines before and after\
    \ every check.\n- Emit a flushed progress line (print(..., flush=True)) at every phase boundary, before and after every\
    \ minute-scale call (model load, GPU forward pass, benchmark, pytest, mypy, cargo, adversarial_verify), and inside every\
    \ long loop at least once every 60 seconds so no silence gap reaches 600 seconds.\n- Write any file longer than 200 lines\
    \ in chunks of at most 200 lines across multiple tool calls, with a short progress message between calls.\n- Stop measurement\
    \ by 3300 seconds elapsed so 1200 seconds remain for verification and 300 seconds remain for publication inside the 4800-second\
    \ hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id (9990), task_id ('exp9990-acl-complete-cost'), milestone ('2026.12.842'),\
    \ gate_policy ('current_milestone_only_v1'), verdict_class, honest_verdict, health_run, target_model, MODEL_SPECS (['unsloth/Qwen3.8-27B-GGUF']),\
    \ inference_substrate_class ('model_load_no_generation'), generated_tokens (0), verifier_is_oracle (false), runner_identity,\
    \ phase_timing_basis, phase_timings_s, gpu_telemetry, gpu_monitor_available, concurrent_model_count (1), runner_selection\
    \ ('single_gpu_leased_gpu1'), service_cost_ready_score, adaptation_cost_ready_score, cost_inventory_ready_score, total_live_forwards\
    \ (600), process_count (3), test300_label_access_count (0), test300_span_access_count (0), max_cross_process_prob_diff,\
    \ native_max_abs_prob_diff, native_decision_parity_rate, prep_reuse_ab_summary, prep_reuse_max_abs_diff, cold_model_load_timings_s,\
    \ persistent_model_amortization_summary, amdahl_ceiling_summary, adaptation_guard_overhead, external_hardware_operation_map,\
    \ rows, per_unit_rows, owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python\
    \ -u scripts/experiments/experiment_9990_v842_acl_complete_cost.py --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9991-acl-rust-parity
  title: 'Exp9991: Implement TAUTOLOGY-clean zero-unsafe pure-Rust lettucedetect-acl 22-head item scorer (incl. CGM energy,
    TOUCKAN [2610.29909], & 11-source transfer) plus token/span localization & Pure-CAL240 FST-CP/CiteGuard/HG-CRC/DS-CP/CSA/CLIFT/e-Closure
    parity in crates/carnot-core/src/bin/contrastive_energy_9991.rs proving <=1e-12 float64 parity across all 840 items'
  phase: 4
  track: rust-parity
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 16
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9991_v842_acl_rust_parity.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: gpt-6.1-sol
  agent_type: codex
  gated_on:
  - upstream: exp9986-acl-admission
    artifact_field: acl_admission_ready_score
    op: ==
    value: 1
  - upstream: exp9987-acl-prospective-energy
    artifact_field: acl_static_predictions_ready_score
    op: ==
    value: 1
  prior_failures:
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
  prompt: "CONTEXT:\nImplement Carnot's zero-unsafe pure-Rust production scorer (FR-05/FR-08/NFR-01/NFR-02) for all 840 admitted\
    \ lettucedetect-acl items across all 22 item heads (including cgm_semantic_energy, touckan_energy [2610.29909], kan_tsl_energy,\
    \ svgp_kan_energy, and all 12 zero-shot transfer heads), token/span localization heads, and all Pure-CAL240 decision lanes\
    \ (FST-CP, CiteGuard Span-FDR, HG-CRC, DS-CP, CSA, CLIFT, e-Closure), proving max_abs_prob_diff_all_heads <= 1e-12 and\
    \ 100 percent decision agreement against Python with zero TEST300 label access and zero unsafe blocks. Keep top-level\
    \ schema TAUTOLOGY-clean (single top-level max_abs_prob_diff_all_heads plus nested parity_breakdown, avoiding duplicate\
    \ subset-max float64 ULP collisions). Emit fine-grained subphase timings (launch, input_load, compute, owned_gates, cold_replay,\
    \ artifact_gates, health_run, publication) plus explicit task_timestamps and task_clock_reference per V841 operational\
    \ retro.\n\nEXISTING CODE TO READ FIRST:\n- crates/carnot-core/src/bin/contrastive_energy_9962.rs (READ-ONLY passed V840\
    \ 21-head + TOUCKAN Rust reference)\n- crates/carnot-core/src/bin/contrastive_energy_9911.rs (READ-ONLY passed V836 token/span\
    \ Rust parity reference)\n- python/carnot/reporting/mmlupro_rust_parity_9962.py (READ-ONLY passed V840 Python wrapper)\n\
    - results/experiment_9986_v842_acl_admission.json (READ-ONLY)\n- results/experiment_9987_v842_acl_prospective_energy.json\
    \ (READ-ONLY)\n\nTASK:\nImplement and verify zero-unsafe pure-Rust parity on all 840 lettucedetect-acl items in new V842-owned\
    \ files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-acl-rust-parity-9991/spec.md\n  \
    \ - crates/carnot-core/src/bin/contrastive_energy_9991.rs\n   - python/carnot/reporting/acl_rust_parity_9991.py\n   -\
    \ scripts/experiments/experiment_9991_v842_acl_rust_parity.py\n   - tests/python/test_v842_acl_rust_parity_9991.py\n2.\
    \ Verify cargo fmt --check, cargo clippy -p carnot-core --bin contrastive_energy_9991 -- -D warnings, cargo test -p carnot-core\
    \ --bin contrastive_energy_9991, cargo build --release -p carnot-core --bin contrastive_energy_9991, zero unsafe blocks,\
    \ max_abs_prob_diff_all_heads <= 1e-12, token_max_abs_diff <= 1e-12, decision_agreement_rate == 1.0, and descriptive batch\
    \ speedup (reported measurement only, never a gate).\n3. VALIDATION GATE POLICY (gate_policy = current_milestone_only_v1):\n\
    - Compute every *_ready_score strictly from checks of code created or changed in milestone 2026.12.842 plus every existing\
    \ test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (fixing V840 Exp9961): import every helper directly from its defining module (never access\
    \ implicitly re-exported symbols on another milestone module). Run mypy --config-file=/dev/null --strict --follow-imports=silent\
    \ --ignore-missing-imports cleanly with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and\
    \ exact experiment_id in owned unit tests.\n- Emit target_model provenance explicitly on every artifact, gate_policy =\
    \ 'current_milestone_only_v1', verdict_class (closed enum: positive | circular_positive | null | blocked | disqualified\
    \ | partial — never use partial for external upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows,\
    \ runner_identity, phase_timing_basis, and runner-entry append-only monotonic phase_timings_s.\n\nCONCRETE STEPS:\n1.\
    \ Initialize monotonic runner-entry phase clocks and emit a flushed startup progress line.\n2. Read the V840 and V836\
    \ Rust references and write openspec/capabilities/v842-acl-rust-parity-9991/spec.md.\n3. Implement contrastive_energy_9991.rs,\
    \ acl_rust_parity_9991.py, and experiment_9991_v842_acl_rust_parity.py in <=200-line chunks using direct imports and unified\
    \ verifier_check. Print flushed progress lines after each chunk.\n4. Run cargo fmt/clippy/test/build --release and score\
    \ all 840 items + token traces in Rust vs Python, printing flushed progress lines before and after every cargo command.\n\
    5. Write tests/python/test_v842_acl_rust_parity_9991.py reaching 100.0 percent owned statement coverage (asserting milestone=='2026.12.842',\
    \ task_id, experiment_id, all 4 verifier_check branches, and zero unsafe verification).\n6. Run owned pytest + coverage,\
    \ ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s).\
    \ Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (9991), task_id ('exp9991-acl-rust-parity'), milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class,\
    \ honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle\
    \ (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, acl_rust_parity_ready_score,\
    \ item_count (840), head_count (22), token_head_count, max_abs_prob_diff_all_heads, token_max_abs_diff, decision_agreement_rate,\
    \ unsafe_block_count (0), descriptive_batch_speedup_x, parity_breakdown, label_access_count (0), rows, per_unit_rows,\
    \ owned_statement_coverage, gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9991_v842_acl_rust_parity.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
- id: exp9992-capstone
  title: 'Exp9992: Unconditionally reconcile all 14 V842 outcomes (Exp9979-Exp9992), recompute stable G1-G4 via publication_gate.py
    --json, preserve V789-V841 lineage read-only (53 milestones), emit fine-grained subphase profiling separating compute
    vs owned_gates vs cold_replay vs health_run (per V841 retro), integrate L_pad=1024 qualification and 12-benchmark Mycelium
    k=3 long-form synthesis update, assert milestone==2026.12.842 & task_id identity on every row, and freeze honest continuation
    boundaries for V843'
  phase: 4
  track: synthesis
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 14
  per_unit_rows: true
  milestone: 2026.12.842
  deliverable: results/experiment_9992_v842_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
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
  prompt: "CONTEXT:\nUnconditionally reconcile all 14 V842 outcomes (Exp9979-Exp9992) in new V842-owned files only, recompute\
    \ stable publication gates G1-G4 via scripts/publication_gate.py --json, preserve V789-V841 historical lineage read-only\
    \ (53 milestones), integrate Exp9981 L_pad=1024 runtime qualification and Exp9989 12-benchmark Mycelium k=3 long-form\
    \ synthesis update (N=3,500), and freeze honest continuation boundaries for V843.\nPer V841 operational retro (results/operational_retro_2026_12_841.json,\
    \ sha256:154715af08daf29d0e08e6484918c26e8147c3f08cdacdbdc2987c51bb24e52f), Exp9978 took 10.11 min because owned_tests,\
    \ cold_replay, and health_run were grouped into one coarse 'validation' span (605.9s) while compute took 0.0025s. Exp9992\
    \ MUST emit fine-grained append-only monotonic subphase spans separating launch, input_load, compute, owned_gates, cold_replay,\
    \ artifact_gates, health_run, and publication alongside explicit task_timestamps and task_clock_reference.\nPreserved\
    \ V841 anchors on disk:\n- Preserved V841 design: openspec/change-proposals/research-roadmap-v841-preserved-20261208.md\
    \ (sha256:546dd6ff13604ddd76eb269f05a2640fd81e29fbe57788ccff5dde914e57e6c0)\n- Preserved V841 queue: openspec/change-proposals/research-roadmap-v841-queue-preserved-20261208.yaml\
    \ (sha256:25ed2e2a23826826ccee6cd2dd22f209f59105b35ebf2ab121dd6549a7eb8ea2)\n- V841 capstone inputs: openspec/change-proposals/v841-capstone-inputs.json\
    \ (sha256:1c0015dc32808c8f5973ab6c23c29e09a5c227c065c59a097a7814e93cce2d6b)\n- V841 capstone: results/experiment_9978_v841_capstone.json\
    \ (sha256:b5b52871af5f57c4a90e440498856a79490c5e3d30760373402a1b7b996d38d9)\n\nEXISTING CODE TO READ FIRST:\n- python/carnot/reporting/v841_capstone.py\
    \ (READ-ONLY passed V841 reference)\n- python/carnot/reporting/v841_capstone_evidence.py (READ-ONLY)\n- scripts/experiments/experiment_9978_v841_capstone.py\
    \ (READ-ONLY)\n- tests/python/test_v841_capstone_9978.py (READ-ONLY)\n- openspec/change-proposals/v841-capstone-inputs.json\
    \ (READ-ONLY)\n\nTASK:\nReconcile all 14 V842 outcomes unconditionally under gate_policy = current_milestone_only_v1 in\
    \ new V842-owned files only.\n1. Create ONLY new V842-owned files:\n   - openspec/capabilities/v842-capstone-9992/spec.md\n\
    \   - openspec/change-proposals/v842-capstone-inputs.json\n   - python/carnot/reporting/v842_capstone.py\n   - python/carnot/reporting/v842_capstone_evidence.py\n\
    \   - scripts/experiments/experiment_9992_v842_capstone.py\n   - tests/python/test_v842_capstone_9992.py\n2. Authenticate\
    \ all 14 V842 deliverables by SHA256 (handling passed, null, blocked, disqualified, or missing producers honestly), recompute\
    \ G1-G4 via scripts/publication_gate.py --json, preserve V789-V841 lineage read-only (historical_lineage_count=53), explicitly\
    \ assert milestone == '2026.12.842' and exact task_id/experiment_id on every row, report identity_issues, never substitute\
    \ administrative readiness for scientific success, never relabel an honest null as a win, and keep verdict_class='blocked'\
    \ (not 'partial') if external upstream blocks prevent reconciliation (or 'positive' when all 14 outcomes reconcile cleanly\
    \ as administrative reconciliation). Keep primary JSON <10 MB via hashed sidecars.\n3. VALIDATION GATE POLICY (gate_policy\
    \ = current_milestone_only_v1):\n- Compute every *_ready_score strictly from checks of code created or changed in milestone\
    \ 2026.12.842 plus every existing test importing a changed module via AST import inspection. Never modify python/carnot/reporting/historical_contract_inputs.py\
    \ or any older milestone file.\n- Run repository health tests ONLY AFTER all gating checks with a hard time limit (<=600s)\
    \ and record required field health_run (what ran, every failure, every timeout). A health_run result never alters a gate,\
    \ verdict, or score.\n- Wall-clock timings are reported measurements only (never pass/fail assertions, except the external\
    \ Victris 1000 ms reply budget).\n- Unified verifier_check predicate (required on every task, unit-tested across all 4\
    \ severity branches: clean -1, info-only 0, warning 1, critical 2): pass iff not timed_out and loaded and max_severity\
    \ <= 0 and warning_count == 0 and critical_count == 0 and all flags have severity == 'info' and exit_code in (0, 1).\n\
    - Strict mypy direct-import rule (preventing V840 Exp9961 implicit re-exports): import every helper directly from its\
    \ defining module. Run mypy --config-file=/dev/null --strict --follow-imports=silent --ignore-missing-imports cleanly\
    \ with exit code 0.\n- Explicitly assert milestone == '2026.12.842', exact task_id, and exact experiment_id in owned unit\
    \ tests.\n- Per V841 operational retro (results/operational_retro_2026_12_841.json), emit fine-grained runner-entry append-only\
    \ monotonic phase_timings_s separating launch, input_load, compute/measurement, owned_gates, cold_replay, artifact_gates,\
    \ health_run, and publication, plus explicit task_timestamps (started_at_utc, ended_at_utc, wall_time_s) and task_clock_reference.\n\
    - Emit target_model provenance explicitly on every artifact, gate_policy = 'current_milestone_only_v1', verdict_class\
    \ (closed enum: positive | circular_positive | null | blocked | disqualified | partial — never use partial for external\
    \ upstream blocks), honest_verdict, gate_check_summary, rows, per_unit_rows, runner_identity, and phase_timing_basis.\n\
    \nCONCRETE STEPS:\n1. Initialize fine-grained monotonic runner-entry phase clocks (launch, input_load, compute, owned_gates,\
    \ cold_replay, artifact_gates, health_run, publication) and emit a flushed startup progress line.\n2. Read the V841 capstone\
    \ references and write openspec/capabilities/v842-capstone-9992/spec.md and openspec/change-proposals/v842-capstone-inputs.json.\n\
    3. Implement v842_capstone.py, v842_capstone_evidence.py, and experiment_9992_v842_capstone.py in <=200-line chunks using\
    \ direct imports and unified verifier_check. Print flushed progress lines after each chunk.\n4. Run scripts/publication_gate.py\
    \ --json, reconcile all 14 V842 artifacts, write hashed sidecars so primary JSON stays <10 MB, and verify rollover-safe\
    \ V789-V841 lineage (53 milestones).\n5. Write tests/python/test_v842_capstone_9992.py reaching 100.0 percent owned statement\
    \ coverage (asserting milestone=='2026.12.842', exact task_id, exact experiment_id, all 4 verifier_check branches, fine-grained\
    \ phase_timings_s keys, identity-issue detection, and rollover-safe authentication).\n6. Run owned pytest + coverage,\
    \ ruff, format, strict mypy, spec coverage, cold replay, adversarial_verify.py, row lint, then bounded health_run (<=600s).\
    \ Print flushed progress lines before and after every check.\n- Emit a flushed progress line (print(..., flush=True))\
    \ at every phase boundary, before and after every minute-scale call (model load, GPU forward pass, benchmark, pytest,\
    \ mypy, cargo, adversarial_verify), and inside every long loop at least once every 60 seconds so no silence gap reaches\
    \ 600 seconds.\n- Write any file longer than 200 lines in chunks of at most 200 lines across multiple tool calls, with\
    \ a short progress message between calls.\n- Stop measurement by 3300 seconds elapsed so 1200 seconds remain for verification\
    \ and 300 seconds remain for publication inside the 4800-second hard cap.\n\nREQUIRED ARTIFACT FIELDS:\nexperiment_id\
    \ (9992), task_id ('exp9992-capstone'), milestone ('2026.12.842'), gate_policy ('current_milestone_only_v1'), verdict_class,\
    \ honest_verdict, health_run, target_model, MODEL_SPECS ([]), inference_substrate_class ('no_model_load'), verifier_is_oracle\
    \ (false), runner_identity, phase_timing_basis, phase_timings_s, task_timestamps, task_clock_reference, reconciliation_ready_score,\
    \ g1, g2, g3, g4, paper_ready, unmet_gates, identity_issues, authentication_issues, historical_lineage_count (53), pad1024_runtime_summary,\
    \ acl_cohort_and_shards_summary, acl_science_summary, twelve_benchmark_mycelium_summary, shifted_learning_summary, acl_cost_summary,\
    \ acl_rust_parity_summary, victris_summary, continuation_decisions, outcome_rows, rows, per_unit_rows, owned_statement_coverage,\
    \ gate_check_summary.\n\nRun: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9992_v842_capstone.py\
    \ --date {date}. Do NOT push. Do NOT modify scripts/research_conductor.py."
```
